"""Clean-to-Corrupted Feature + Logit Knowledge Distillation & Post-Hoc Bias Fusion for Track B."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dataset import (
    CLASS_NAMES,
    EVAL_CONDITIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRACK_B_CONDITIONS,
    DeepWeedsDataset,
    apply_training_corruptions,
    build_eval_loaders,
    build_geometric_transform,
    compute_class_weights_from_labels,
)
import model as model_lib


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a distinct numpy/python RNG seed."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def safe_torch_save(obj: object, path: str, retries: int = 3) -> None:
    """Ensure parent directory exists and write checkpoint atomically with retries (Drive FUSE safe)."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            os.makedirs(parent, exist_ok=True)
            tmp_path = f"{abs_path}.tmp.{os.getpid()}"
            torch.save(obj, tmp_path)
            os.replace(tmp_path, abs_path)
            return
        except Exception as e:
            last_err = e
            try:
                if "tmp_path" in locals() and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            if attempt < retries:
                time.sleep(1.5 * attempt)
    # Final direct-write fallback if atomic replace failed on FUSE
    os.makedirs(parent, exist_ok=True)
    try:
        torch.save(obj, abs_path)
    except Exception as e:
        raise RuntimeError(f"Failed to save checkpoint to {abs_path} after {retries} attempts: {last_err}; direct fallback error: {e}") from e


def safe_write_json(obj: object, path: str, retries: int = 3) -> None:
    """Ensure parent directory exists and write JSON atomically with retries."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    for attempt in range(1, retries + 1):
        try:
            os.makedirs(parent, exist_ok=True)
            tmp_path = f"{abs_path}.tmp.{os.getpid()}"
            with open(tmp_path, "w") as f:
                json.dump(obj, f, indent=2)
            os.replace(tmp_path, abs_path)
            return
        except Exception:
            if attempt < retries:
                time.sleep(1.0 * attempt)
    os.makedirs(parent, exist_ok=True)
    with open(abs_path, "w") as f:
        json.dump(obj, f, indent=2)


class ModelEMA:
    """Dependency-free Exponential Moving Average of model weights + buffers."""

    def __init__(self, net: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(net).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, net: nn.Module, step: int) -> None:
        # Warm up decay early in training so EMA tracks fast initial progress
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = net.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def build_optimizer(net: nn.Module, lr: float, weight_decay: float, extra_params: Sequence[nn.Parameter] = ()) -> torch.optim.AdamW:
    """AdamW with decoupled weight decay (no decay on biases or normalization layers)."""
    decay_params, no_decay_params = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    for p in extra_params:
        if p.requires_grad:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float = 1e-3,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, min(warmup_epochs, total_epochs - 1))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, total_epochs - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 0.4,
    prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch-level Mixup/CutMix returning soft one-hot targets for stronger teacher generalization."""
    y_soft = F.one_hot(targets, num_classes=num_classes).float()
    if np.random.random() > prob or images.size(0) < 2:
        return images, y_soft

    bs, _, h, w = images.shape
    perm = torch.randperm(bs, device=images.device)
    if np.random.random() < 0.5 and mixup_alpha > 0:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed = lam * images + (1.0 - lam) * images[perm]
        y_mix = lam * y_soft + (1.0 - lam) * y_soft[perm]
        return mixed, y_mix

    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    cut_ratio = math.sqrt(1.0 - lam)
    cut_w = int(w * cut_ratio)
    cut_h = int(h * cut_ratio)
    cx = int(np.random.randint(0, w))
    cy = int(np.random.randint(0, h))
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - float((x2 - x1) * (y2 - y1)) / float(w * h)
    y_mix = lam_adj * y_soft + (1.0 - lam_adj) * y_soft[perm]
    return mixed, y_mix


def soft_target_ce(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    class_weights: torch.Tensor,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Weighted cross-entropy supporting Mixup/CutMix soft targets."""
    num_classes = logits.size(1)
    if label_smoothing > 0.0:
        soft_targets = soft_targets * (1.0 - label_smoothing) + label_smoothing / num_classes
    log_probs = F.log_softmax(logits, dim=1)
    weighted = -soft_targets * log_probs * class_weights.unsqueeze(0)
    sample_weight = (soft_targets * class_weights.unsqueeze(0)).sum(dim=1).clamp_min(1e-6)
    return (weighted.sum(dim=1) / sample_weight).mean()


class CleanTeacherDataset(Dataset):
    """Clean + zero-black-corner geometric + mild photometric dataset for teacher training."""

    def __init__(self, images_dir: str, csv_path: str, img_size: int = 256) -> None:
        self.samples: List[Tuple[str, int]] = []
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                self.samples.append((os.path.join(images_dir, row["Filename"].strip()), int(row["Label"])))
        self.geo_tf = build_geometric_transform(img_size)
        self.photo_tf = transforms.ColorJitter(brightness=0.20, contrast=0.20)
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def compute_class_weights(self, num_classes: int = 9, power: float = 0.5) -> torch.Tensor:
        return compute_class_weights_from_labels([lbl for _, lbl in self.samples], num_classes=num_classes, power=power)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = self.geo_tf(im.convert("RGB"))
            if np.random.random() < 0.5:
                img = self.photo_tf(img)
        return self.to_tensor(img), label


class PairedDistillationDataset(Dataset):
    """Aligned (clean_tensor, student_tensor, label) sharing identical zero-black-corner geometric crops."""

    def __init__(self, images_dir: str, csv_path: str, img_size: int = 256, erasing_p: float = 0.15) -> None:
        self.img_size = img_size
        self.samples: List[Tuple[str, int]] = []
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                self.samples.append((os.path.join(images_dir, row["Filename"].strip()), int(row["Label"])))
        self.geo_tf = build_geometric_transform(img_size)
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.cutout = transforms.RandomErasing(p=erasing_p, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random")

    def compute_class_weights(self, num_classes: int = 9, power: float = 0.5) -> torch.Tensor:
        return compute_class_weights_from_labels([lbl for _, lbl in self.samples], num_classes=num_classes, power=power)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            base_img = self.geo_tf(im.convert("RGB"))
        clean_tensor = self.to_tensor(base_img)
        student_img = apply_training_corruptions(base_img, img_size=self.img_size)
        student_tensor = self.cutout(self.to_tensor(student_img))
        return clean_tensor, student_tensor, label


@torch.no_grad()
def collect_logits(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    net.eval()
    all_logits, all_targets = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = net(images).float().cpu().numpy()
        all_logits.append(logits)
        all_targets.append(targets.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


@torch.no_grad()
def evaluate_multi_condition(
    net: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    bias_delta: np.ndarray | None = None,
) -> Dict[str, float]:
    """Evaluate across every Track B condition + compound, computing Robust & Worst-Condition Macro F1."""
    scores: Dict[str, float] = {}
    for cond, loader in loaders.items():
        logits, targets = collect_logits(net, loader, device)
        if bias_delta is not None:
            logits = logits + bias_delta[None, :]
        preds = np.argmax(logits, axis=1)
        scores[cond] = round(100.0 * float(f1_score(targets, preds, average="macro", zero_division=0)), 3)

    track_b_vals = [scores[c] for c in TRACK_B_CONDITIONS if c in scores]
    scores["robust_macro_f1"] = round(float(np.mean(track_b_vals)), 3)
    scores["worst_condition_macro_f1"] = round(float(np.min(track_b_vals)), 3)
    return scores


def optimize_logit_bias(
    val_logits_by_cond: Dict[str, Tuple[np.ndarray, np.ndarray]],
    num_classes: int = 9,
    l2_reg: float = 0.015,
    rounds: int = 4,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Zero-cost coordinate ascent tuning of a 9-element class bias fused into classifier.bias."""
    conds = [c for c in TRACK_B_CONDITIONS if c in val_logits_by_cond]

    def objective(b: np.ndarray) -> Tuple[float, Dict[str, float]]:
        per_cond: Dict[str, float] = {}
        for c in conds:
            logits, y = val_logits_by_cond[c]
            preds = np.argmax(logits + b[None, :], axis=1)
            per_cond[c] = 100.0 * float(f1_score(y, preds, average="macro", zero_division=0))
        mean_f1 = float(np.mean(list(per_cond.values())))
        worst_f1 = float(np.min(list(per_cond.values())))
        per_cond["robust_macro_f1"] = round(mean_f1, 3)
        per_cond["worst_condition_macro_f1"] = round(worst_f1, 3)
        score = 0.85 * mean_f1 + 0.15 * worst_f1 - l2_reg * float(np.sum(b * b))
        return score, per_cond

    bias = np.zeros(num_classes, dtype=np.float32)
    best_obj, best_metrics = objective(bias)
    step_grid = [0.25, 0.12, 0.06, 0.03]

    for r in range(min(rounds, len(step_grid))):
        step = step_grid[r]
        improved = True
        while improved:
            improved = False
            for cls_idx in range(num_classes):
                for delta in (-step, step):
                    cand = bias.copy()
                    cand[cls_idx] += delta
                    cand -= cand.mean()  # Keep shift-invariant sum = 0
                    obj, metrics = objective(cand)
                    if obj > best_obj + 1e-5:
                        bias = cand
                        best_obj = obj
                        best_metrics = metrics
                        improved = True
    return bias, best_metrics


def train_teacher(
    args: argparse.Namespace,
    teacher_backbone: str,
    save_path: str,
    device: torch.device,
    use_amp: bool,
) -> str:
    num_classes = len(CLASS_NAMES)
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    val_csv = os.path.join(args.labels_dir, f"val_subset{args.subset}.csv")

    train_ds = CleanTeacherDataset(args.images_dir, train_csv, img_size=args.img_size)
    val_loaders = build_eval_loaders(
        args.images_dir,
        val_csv,
        conditions=["clean"],
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) > args.batch_size),
        worker_init_fn=seed_worker,
        persistent_workers=(args.num_workers > 0),
    )

    teacher = model_lib.build_model(
        backbone=teacher_backbone,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        drop_rate=0.1,
        drop_path_rate=0.2,
    ).to(device)
    ema = ModelEMA(teacher, decay=args.ema_decay)

    class_weights = train_ds.compute_class_weights(num_classes, power=args.weight_power).to(device)
    optimizer = build_optimizer(teacher, lr=args.teacher_lr, weight_decay=args.teacher_wd)
    scheduler = build_warmup_cosine_scheduler(optimizer, args.teacher_epochs, args.teacher_warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    done_marker = save_path + ".done"
    resume_teacher_path = save_path + ".resume.pth"
    if args.resume and os.path.isfile(save_path) and os.path.isfile(done_marker):
        print(f"\n=== [STAGE 1] Skipping completed Teacher ({teacher_backbone}): {save_path} ===", flush=True)
        return save_path

    best_f1 = -1.0
    step = 0
    start_epoch = 1
    if args.resume and os.path.isfile(resume_teacher_path):
        tckpt = torch.load(resume_teacher_path, map_location=device, weights_only=False)
        teacher.load_state_dict(tckpt["teacher"])
        ema.ema.load_state_dict(tckpt["ema"])
        optimizer.load_state_dict(tckpt["optimizer"])
        scheduler.load_state_dict(tckpt["scheduler"])
        start_epoch = int(tckpt["epoch"]) + 1
        step = int(tckpt.get("step", 0))
        best_f1 = float(tckpt.get("best_f1", -1.0))
        print(f"Resumed Teacher ({teacher_backbone}) from epoch {start_epoch - 1} (best clean F1={best_f1:.2f}%)", flush=True)

    print(f"\n=== [STAGE 1] Training Teacher: {teacher_backbone} ({args.teacher_epochs} epochs) ===", flush=True)
    for epoch in range(start_epoch, args.teacher_epochs + 1):
        t0 = time.time()
        teacher.train()
        running_loss, total_n = 0.0, 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            mixed_imgs, soft_targets = apply_mixup_cutmix(
                images,
                targets,
                num_classes=num_classes,
                prob=0.5,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = teacher(mixed_imgs)
                loss = soft_target_ce(logits, soft_targets, class_weights, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            ema.update(teacher, step)

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            total_n += bs

        scheduler.step()
        val_clean = evaluate_multi_condition(ema.ema, val_loaders, device)["clean"]
        marker = ""
        if val_clean > best_f1:
            best_f1 = val_clean
            safe_torch_save(
                {
                    "model_state_dict": ema.ema.state_dict(),
                    "backbone": teacher_backbone,
                    "epoch": epoch,
                    "val_clean_macro_f1": val_clean,
                    "class_names": CLASS_NAMES,
                },
                save_path,
            )
            marker = "  <-- BEST TEACHER"
        safe_torch_save(
            {
                "epoch": epoch,
                "step": step,
                "best_f1": best_f1,
                "teacher": teacher.state_dict(),
                "ema": ema.ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            resume_teacher_path,
        )
        print(
            f"Teacher Epoch {epoch:02d}/{args.teacher_epochs:02d} ({time.time() - t0:.1f}s) | "
            f"Loss: {running_loss / max(total_n, 1):.4f} | Val Clean F1: {val_clean:.2f}%{marker}",
            flush=True,
        )
    safe_write_json(
        {"backbone": teacher_backbone, "teacher_epochs": args.teacher_epochs, "best_val_clean_macro_f1": best_f1},
        done_marker,
    )
    if os.path.isfile(resume_teacher_path):
        try:
            os.remove(resume_teacher_path)
        except OSError:
            pass
    return save_path


def train_student_kd(
    args: argparse.Namespace,
    teacher_ckpts: List[str],
    device: torch.device,
    use_amp: bool,
) -> None:
    num_classes = len(CLASS_NAMES)
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    val_csv = os.path.join(args.labels_dir, f"val_subset{args.subset}.csv")
    test_csv = os.path.join(args.labels_dir, f"test_subset{args.subset}.csv")

    paired_ds = PairedDistillationDataset(
        args.images_dir,
        train_csv,
        img_size=args.img_size,
        erasing_p=args.erasing_p,
    )
    val_loaders = build_eval_loaders(
        args.images_dir,
        val_csv,
        conditions=EVAL_CONDITIONS,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    test_loaders = build_eval_loaders(
        args.images_dir,
        test_csv,
        conditions=EVAL_CONDITIONS,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    train_loader = DataLoader(
        paired_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(paired_ds) > args.batch_size),
        worker_init_fn=seed_worker,
        persistent_workers=(args.num_workers > 0),
    )

    # Load frozen teacher(s)
    teachers: List[nn.Module] = []
    teacher_dims: List[int] = []
    for ckpt_path in teacher_ckpts:
        t_net, t_meta = model_lib.load_checkpoint(ckpt_path, device=device, num_classes=num_classes)
        for p in t_net.parameters():
            p.requires_grad_(False)
        teachers.append(t_net.eval())
        teacher_dims.append(model_lib.get_embedding_dim(t_net, img_size=args.img_size))
        print(f"Loaded frozen Teacher ({t_meta['backbone']}): {ckpt_path} [emb_dim={teacher_dims[-1]}]")

    # Build Student + training-only feature projectors (discarded at export)
    student = model_lib.build_model(
        backbone=args.student_backbone,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
    ).to(device)
    if args.student_init and os.path.isfile(args.student_init):
        student, _ = model_lib.load_checkpoint(
            args.student_init,
            device=device,
            num_classes=num_classes,
            backbone=args.student_backbone,
        )
        student.train()
        print(f"Initialized Student from checkpoint: {args.student_init}")

    student_dim = model_lib.get_embedding_dim(student, img_size=args.img_size)
    projectors = nn.ModuleList([nn.Linear(student_dim, td).to(device) for td in teacher_dims])
    ema = ModelEMA(student, decay=args.ema_decay)

    class_weights = paired_ds.compute_class_weights(num_classes, power=args.weight_power).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    kl_criterion = nn.KLDivLoss(reduction="batchmean")

    optimizer = build_optimizer(
        student,
        lr=args.student_lr,
        weight_decay=args.student_wd,
        extra_params=list(projectors.parameters()),
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, args.student_epochs, args.student_warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    resume_path = os.path.join(args.output_dir, "last_checkpoint.pth")
    start_epoch = 1
    step = 0
    history: List[Dict[str, object]] = []

    if args.resume and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["student"])
        ema.ema.load_state_dict(ckpt["ema"])
        projectors.load_state_dict(ckpt["projectors"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        step = int(ckpt.get("step", 0))
        best_score = tuple(ckpt.get("best_score", (-1.0, -1.0)))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        print(f"Resumed Student KD from epoch {start_epoch - 1} (best robust={best_score[0]:.2f}%)")

    T = args.temperature
    alpha = args.alpha
    beta = args.feat_weight

    print(
        f"\n=== [STAGE 2] Clean-to-Corrupted Feature+Logit KD -> {args.student_backbone} "
        f"({args.student_epochs} epochs, params={model_lib.count_parameters(student)/1e6:.2f}M) ==="
    )
    for epoch in range(start_epoch, args.student_epochs + 1):
        t0 = time.time()
        student.train()
        projectors.train()
        running_loss, total_n = 0.0, 0

        for clean_imgs, student_imgs, targets in train_loader:
            clean_imgs = clean_imgs.to(device, non_blocking=True)
            student_imgs = student_imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    t_logits_list, t_feats_list = [], []
                    for t_net in teachers:
                        tl, tf = model_lib.forward_with_features(t_net, clean_imgs)
                        t_logits_list.append(tl.float())
                        t_feats_list.append(tf.float())
                    teacher_logits = torch.stack(t_logits_list, dim=0).mean(dim=0)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                student_logits, student_feats = model_lib.forward_with_features(student, student_imgs)
                ce_loss = ce_criterion(student_logits, targets)
                kd_loss = kl_criterion(
                    F.log_softmax(student_logits.float() / T, dim=1),
                    F.softmax(teacher_logits / T, dim=1),
                ) * (T * T)

                feat_loss = torch.zeros((), device=device)
                if beta > 0.0:
                    for proj, t_feat in zip(projectors, t_feats_list):
                        s_proj = F.normalize(proj(student_feats.float()), dim=1)
                        t_norm = F.normalize(t_feat, dim=1)
                        feat_loss = feat_loss + (1.0 - (s_proj * t_norm).sum(dim=1)).mean()
                    feat_loss = feat_loss / float(len(teachers))

                loss = (1.0 - alpha) * ce_loss + alpha * kd_loss + beta * feat_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(projectors.parameters()), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            ema.update(student, step)

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            total_n += bs

        scheduler.step()

        # Full multi-condition validation on final 15 epochs or every eval_every epochs
        do_full_eval = (epoch % args.eval_every == 0) or (epoch >= args.student_epochs - 15) or (epoch == 1)
        eval_subset = val_loaders if do_full_eval else {"clean": val_loaders["clean"], "compound": val_loaders["compound"]}
        val_metrics = evaluate_multi_condition(ema.ema, eval_subset, device)

        entry: Dict[str, object] = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(total_n, 1), 4),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            **val_metrics,
        }
        history.append(entry)

        marker = ""
        if do_full_eval:
            cand_score = (val_metrics["robust_macro_f1"], val_metrics["worst_condition_macro_f1"])
            if cand_score > best_score:
                best_score = cand_score
                best_epoch = epoch
                safe_torch_save(
                    {
                        "model_state_dict": ema.ema.state_dict(),
                        "backbone": args.student_backbone,
                        "img_size": args.img_size,
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                        "class_names": CLASS_NAMES,
                    },
                    best_ckpt_path,
                )
                marker = "  <-- BEST STUDENT"

        # Always persist resumable checkpoint (Colab disconnect safety)
        safe_torch_save(
            {
                "epoch": epoch,
                "step": step,
                "student": student.state_dict(),
                "ema": ema.ema.state_dict(),
                "projectors": projectors.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "history": history,
            },
            resume_path,
        )

        print(
            f"Student Epoch {epoch:02d}/{args.student_epochs:02d} ({time.time() - t0:.1f}s) | "
            f"Loss: {entry['train_loss']:.4f} | Clean: {val_metrics['clean']:.2f}% | "
            f"Robust: {val_metrics['robust_macro_f1']:.2f}% | Worst: {val_metrics['worst_condition_macro_f1']:.2f}%{marker}",
            flush=True,
        )

    # Stage 3: Post-hoc Macro-F1 logit-bias optimization fused into classifier.bias
    best_net, best_meta = model_lib.load_checkpoint(best_ckpt_path, device=device, num_classes=num_classes)
    raw_test_metrics = evaluate_multi_condition(best_net, test_loaders, device)

    fused_ckpt_path = os.path.join(args.output_dir, "best_model_fused.pth")
    bias_vec = np.zeros(num_classes, dtype=np.float32)
    fused_val_metrics = best_meta.get("val_metrics", {})
    fused_test_metrics = raw_test_metrics

    if not args.skip_bias_tuning:
        print("\n=== [STAGE 3] Optimizing Zero-Cost Macro-F1 Logit Bias on Validation ===")
        val_logits_map = {c: collect_logits(best_net, val_loaders[c], device) for c in TRACK_B_CONDITIONS}
        bias_vec, fused_val_metrics = optimize_logit_bias(val_logits_map, num_classes=num_classes)
        base_val = best_meta.get("val_metrics", {})
        if fused_val_metrics["robust_macro_f1"] >= base_val.get("robust_macro_f1", -1.0):
            fused_net = copy.deepcopy(best_net)
            fused_net = model_lib.reparameterize_if_supported(fused_net)
            model_lib.fuse_logit_bias(fused_net, bias_vec)
            fused_test_metrics = evaluate_multi_condition(fused_net, test_loaders, device)
            safe_torch_save(
                {
                    "model_state_dict": fused_net.state_dict(),
                    "backbone": args.student_backbone,
                    "img_size": args.img_size,
                    "epoch": best_epoch,
                    "logit_bias_delta": [round(float(v), 5) for v in bias_vec],
                    "val_metrics": fused_val_metrics,
                    "class_names": CLASS_NAMES,
                },
                fused_ckpt_path,
            )
            print(
                f"Fused Bias Val Robust F1: {base_val.get('robust_macro_f1', 0):.2f}% -> "
                f"{fused_val_metrics['robust_macro_f1']:.2f}% | "
                f"Worst: {base_val.get('worst_condition_macro_f1', 0):.2f}% -> "
                f"{fused_val_metrics['worst_condition_macro_f1']:.2f}%"
            )
        else:
            print("Bias tuning did not improve validation Robust F1; keeping raw EMA weights.")
            safe_torch_save(torch.load(best_ckpt_path, map_location="cpu", weights_only=False), fused_ckpt_path)

    metrics_out = {
        "student_backbone": args.student_backbone,
        "teacher_ckpts": teacher_ckpts,
        "best_epoch": best_epoch,
        "best_val_robust_macro_f1": best_score[0],
        "best_val_worst_condition_macro_f1": best_score[1],
        "test_metrics_raw_fp32": raw_test_metrics,
        "test_metrics_fused_fp32": fused_test_metrics,
        "logit_bias_delta": [round(float(v), 5) for v in bias_vec],
        "args": vars(args),
        "history": history,
    }
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    safe_write_json(metrics_out, metrics_path)

    print("\n=== FINAL HELD-OUT TEST (FP32 Fused Student) ===")
    print(json.dumps(fused_test_metrics, indent=2))
    print(f"Saved metrics -> {metrics_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Improved Track B Feature+Logit KD with Multi-Condition Validation.")
    p.add_argument("--images-dir", default="../DeepWeeds/images")
    p.add_argument("--labels-dir", default="../DeepWeeds/labels")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output-dir", default="runs/track_b_v2")
    p.add_argument("--stage", choices=["both", "teacher", "student"], default="both")
    p.add_argument("--teacher-backbones", nargs="+", default=[model_lib.DEFAULT_TEACHER_BACKBONE])
    p.add_argument("--teacher-ckpts", nargs="*", default=[])
    p.add_argument("--student-backbone", default=model_lib.DEFAULT_STUDENT_BACKBONE)
    p.add_argument("--student-init", default="")
    p.add_argument("--teacher-epochs", type=int, default=28)
    p.add_argument("--teacher-warmup", type=int, default=3)
    p.add_argument("--teacher-lr", type=float, default=2e-4)
    p.add_argument("--teacher-wd", type=float, default=2e-2)
    p.add_argument("--student-epochs", type=int, default=70)
    p.add_argument("--student-warmup", type=int, default=5)
    p.add_argument("--student-lr", type=float, default=5e-4)
    p.add_argument("--student-wd", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--temperature", type=float, default=3.5)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--feat-weight", type=float, default=0.35)
    p.add_argument("--weight-power", type=float, default=0.5)
    p.add_argument("--erasing-p", type=float, default=0.15)
    p.add_argument("--drop-rate", type=float, default=0.15)
    p.add_argument("--drop-path-rate", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--skip-bias-tuning", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    teacher_ckpts = list(args.teacher_ckpts)
    if args.stage in ("both", "teacher"):
        teacher_ckpts = []
        for idx, tb in enumerate(args.teacher_backbones):
            ckpt_path = os.path.join(args.output_dir, f"teacher_{idx}_{tb.split('.')[0]}.pth")
            train_teacher(args, tb, ckpt_path, device, use_amp)
            teacher_ckpts.append(ckpt_path)
    elif not teacher_ckpts:
        teacher_ckpts = [
            os.path.join(args.output_dir, f"teacher_{idx}_{tb.split('.')[0]}.pth")
            for idx, tb in enumerate(args.teacher_backbones)
        ]

    if args.stage in ("both", "student"):
        train_student_kd(args, teacher_ckpts, device, use_amp)


if __name__ == "__main__":
    main()
