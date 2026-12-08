"""DeepWeeds dataset utilities with zero-black-corner geometry and Track B multi-condition corruptions."""
from __future__ import annotations

import csv
import io
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

CLASS_NAMES: List[str] = [
    "Chinee apple",
    "Lantana",
    "Parkinsonia",
    "Parthenium",
    "Prickly acacia",
    "Rubber vine",
    "Siam weed",
    "Snake weed",
    "Negative",
]

# Official Track B evaluation conditions (plus compound stress test)
TRACK_B_CONDITIONS: List[str] = [
    "clean",
    "brightness_contrast",
    "blur",
    "jpeg",
    "noise",
    "scale_crop",
]

EVAL_CONDITIONS: List[str] = TRACK_B_CONDITIONS + ["compound"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ReflectRandomRotation:
    """Rotate image up to +-degrees using reflection padding so zero black corners appear."""

    def __init__(self, degrees: float = 180.0) -> None:
        self.degrees = float(degrees)

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = float(np.random.uniform(-self.degrees, self.degrees))
        w, h = img.size
        pad = int(math.ceil(0.5 * (math.hypot(w, h) - min(w, h)))) + 2
        padded = TF.pad(img, [pad, pad, pad, pad], padding_mode="reflect")
        rotated = TF.rotate(padded, angle, interpolation=InterpolationMode.BILINEAR)
        return TF.center_crop(rotated, [h, w])


def build_geometric_transform(img_size: int = 256) -> transforms.Compose:
    """Domain-safe geometric pipeline with zero black corner artifacts."""
    return transforms.Compose([
        ReflectRandomRotation(degrees=180.0),
        transforms.RandomResizedCrop(
            img_size,
            scale=(0.75, 1.0),
            ratio=(0.90, 1.10),
            interpolation=InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
    ])


def _apply_gamma(img: Image.Image, gamma: float) -> Image.Image:
    lut = [int(np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255)) for i in range(256)]
    return img.point(lut * 3)


def _apply_motion_blur(img: Image.Image, rng: np.random.Generator, ksize: int = 5) -> Image.Image:
    """Directional 5x5 motion blur kernel at a random angle (pure PIL, no cv2 required)."""
    angle = float(rng.uniform(0.0, math.pi))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    center = ksize // 2
    for step in np.linspace(-center, center, ksize * 3):
        x = int(round(center + step * cos_a))
        y = int(round(center + step * sin_a))
        if 0 <= x < ksize and 0 <= y < ksize:
            kernel[y, x] = 1.0
    total = float(kernel.sum())
    if total <= 0:
        kernel[center, center] = 1.0
        total = 1.0
    kernel /= total
    return img.filter(ImageFilter.Kernel((ksize, ksize), kernel.flatten().tolist(), scale=1.0, offset=0))


def apply_brightness_contrast(
    img: Image.Image,
    rng: np.random.Generator,
    fixed: bool = False,
) -> Image.Image:
    """Brightness, contrast, and subtle gamma shift (preserves botanical hue)."""
    if fixed:
        img = ImageEnhance.Brightness(img).enhance(0.75)
        img = ImageEnhance.Contrast(img).enhance(0.80)
        return _apply_gamma(img, 1.15)
    b_factor = float(rng.uniform(0.65, 1.35))
    c_factor = float(rng.uniform(0.70, 1.30))
    gamma = float(rng.uniform(0.82, 1.22))
    img = ImageEnhance.Brightness(img).enhance(b_factor)
    img = ImageEnhance.Contrast(img).enhance(c_factor)
    if rng.random() < 0.5:
        img = _apply_gamma(img, gamma)
    return img


def apply_blur(
    img: Image.Image,
    rng: np.random.Generator,
    fixed: bool = False,
) -> Image.Image:
    """Gaussian, directional motion, or box defocus blur."""
    if fixed:
        return img.filter(ImageFilter.GaussianBlur(radius=1.4))
    mode = int(rng.integers(0, 3))
    if mode == 0:
        return img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.5, 2.0))))
    if mode == 1:
        ksize = 3 if rng.random() < 0.45 else 5
        return _apply_motion_blur(img, rng, ksize=ksize)
    return img.filter(ImageFilter.BoxBlur(radius=float(rng.uniform(0.6, 1.8))))


def apply_jpeg(
    img: Image.Image,
    rng: np.random.Generator,
    fixed: bool = False,
) -> Image.Image:
    """JPEG re-compression artifact simulation."""
    quality = 30 if fixed else int(rng.integers(22, 68))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_noise(
    img: Image.Image,
    rng: np.random.Generator,
    fixed: bool = False,
) -> Image.Image:
    """Additive Gaussian or sensor shot (Poisson) noise."""
    arr = np.asarray(img, dtype=np.float32)
    if fixed:
        noisy = arr + rng.normal(0.0, 12.0, arr.shape)
        return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    if rng.random() < 0.65:
        sigma = float(rng.uniform(4.0, 16.0))
        noisy = arr + rng.normal(0.0, sigma, arr.shape)
    else:
        # Shot/Poisson-like intensity-dependent sensor noise
        scale = float(rng.uniform(18.0, 45.0))
        lam = np.clip(arr / 255.0, 0.0, 1.0) * scale
        noisy = (rng.poisson(lam).astype(np.float32) / scale) * 255.0
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


def apply_scale_crop(
    img: Image.Image,
    rng: np.random.Generator,
    img_size: int = 256,
    fixed: bool = False,
) -> Image.Image:
    """Small zoom/crop and bilinear resize simulating camera height or framing shift."""
    w, h = img.size
    frac = 0.86 if fixed else float(rng.uniform(0.80, 0.96))
    cw = max(16, int(round(w * frac)))
    ch = max(16, int(round(h * frac)))
    if fixed:
        left = (w - cw) // 2
        top = (h - ch) // 2
    else:
        left = int(rng.integers(0, max(1, w - cw + 1)))
        top = int(rng.integers(0, max(1, h - ch + 1)))
    cropped = img.crop((left, top, left + cw, top + ch))
    return cropped.resize((img_size, img_size), resample=Image.Resampling.BILINEAR)


def apply_training_corruptions(
    img: Image.Image,
    img_size: int = 256,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Balanced Track B training corruption mix: 35% clean, 45% single-condition, 20% moderate compound."""
    if rng is None:
        rng = np.random.default_rng()
    u = float(rng.random())
    if u < 0.35:
        return img

    ops = [
        lambda im: apply_brightness_contrast(im, rng, fixed=False),
        lambda im: apply_blur(im, rng, fixed=False),
        lambda im: apply_jpeg(im, rng, fixed=False),
        lambda im: apply_noise(im, rng, fixed=False),
        lambda im: apply_scale_crop(im, rng, img_size=img_size, fixed=False),
    ]
    if u < 0.80:
        # Single degradation (matches Track B's per-condition evaluation protocol)
        choice = int(rng.integers(0, len(ops)))
        return ops[choice](img)

    # Moderate compound degradation (2-3 stacked distortions)
    k = int(rng.integers(2, 4))
    order = rng.choice(len(ops), size=k, replace=False)
    out = img
    for idx in order:
        out = ops[int(idx)](out)
    return out


def apply_eval_condition(
    img: Image.Image,
    condition: str,
    sample_idx: int,
    img_size: int = 256,
) -> Image.Image:
    """Deterministic per-sample Track B evaluation condition (unique seed per image)."""
    if condition == "clean":
        return img
    rng = np.random.default_rng(100_003 + sample_idx * 97)
    if condition == "brightness_contrast":
        return apply_brightness_contrast(img, rng, fixed=True)
    if condition == "blur":
        return apply_blur(img, rng, fixed=True)
    if condition == "jpeg":
        return apply_jpeg(img, rng, fixed=True)
    if condition == "noise":
        return apply_noise(img, rng, fixed=True)
    if condition == "scale_crop":
        return apply_scale_crop(img, rng, img_size=img_size, fixed=True)
    if condition == "compound":
        out = apply_brightness_contrast(img, rng, fixed=True)
        out = apply_blur(out, rng, fixed=True)
        out = apply_jpeg(out, rng, fixed=True)
        out = apply_noise(out, rng, fixed=True)
        return out
    raise ValueError(f"Unsupported evaluation condition: {condition}")


def compute_class_weights_from_labels(
    labels: List[int],
    num_classes: int = 9,
    power: float = 0.5,
) -> torch.Tensor:
    """Gentler tempered inverse-frequency class weights w_c ~ N_c^(-power), normalized to mean=1."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (len(labels) / (num_classes * counts)) ** power
    weights = raw / raw.mean()
    return torch.tensor(weights, dtype=torch.float32)


class DeepWeedsDataset(Dataset):
    """DeepWeeds dataset backed by official CSV splits with Track B multi-condition support."""

    def __init__(
        self,
        images_dir: str,
        csv_path: str,
        mode: str = "train",
        img_size: int = 256,
        erasing_p: float = 0.15,
    ) -> None:
        self.images_dir = images_dir
        self.mode = mode  # "train" or any value in EVAL_CONDITIONS
        self.img_size = img_size
        self.samples: List[Tuple[str, int]] = []
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(images_dir, row["Filename"].strip())
                label = int(row["Label"])
                self.samples.append((img_path, label))

        self.geo_tf = build_geometric_transform(img_size)
        self.eval_resize = transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR)
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.cutout = transforms.RandomErasing(
            p=erasing_p,
            scale=(0.02, 0.10),
            ratio=(0.3, 3.3),
            value="random",
        )

    def compute_class_weights(self, num_classes: int = 9, power: float = 0.5) -> torch.Tensor:
        return compute_class_weights_from_labels(
            [lbl for _, lbl in self.samples],
            num_classes=num_classes,
            power=power,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")

        if self.mode == "train":
            img = self.geo_tf(img)
            img = apply_training_corruptions(img, img_size=self.img_size)
            tensor = self.to_tensor(img)
            tensor = self.cutout(tensor)
            return tensor, label

        img = self.eval_resize(img)
        cond = "compound" if self.mode == "corrupted" else self.mode
        img = apply_eval_condition(img, cond, sample_idx=idx, img_size=self.img_size)
        return self.to_tensor(img), label


def build_eval_loaders(
    images_dir: str,
    csv_path: str,
    conditions: List[str] | None = None,
    img_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Dict[str, DataLoader]:
    """Create deterministic evaluation DataLoaders across all requested Track B conditions."""
    conds = conditions or EVAL_CONDITIONS
    pin = torch.cuda.is_available()
    loaders: Dict[str, DataLoader] = {}
    for cond in conds:
        ds = DeepWeedsDataset(images_dir, csv_path, mode=cond, img_size=img_size)
        loaders[cond] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )
    return loaders
