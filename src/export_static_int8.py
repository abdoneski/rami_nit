"""ONNX export, quant_pre_process, class-stratified Static INT8 (<=10 MB), and true RSS/CPU benchmark."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import resource
import sys
import time
import tracemalloc
from typing import Dict, Iterator, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from PIL import Image
import psutil
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import (
    CLASS_NAMES,
    EVAL_CONDITIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRACK_B_CONDITIONS,
    DeepWeedsDataset,
    apply_eval_condition,
)
import model as model_lib


class ExportWrapper(nn.Module):
    """Wraps classifier logits with Softmax probabilities for deployment."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=1)


def export_fp32_onnx(
    weights_path: str,
    onnx_fp32_path: str,
    onnx_prep_path: str,
    img_size: int = 256,
    backbone: str | None = None,
    opset_version: int = 21,
) -> Dict[str, object]:
    net, meta = model_lib.load_checkpoint(weights_path, device="cpu", num_classes=len(CLASS_NAMES), backbone=backbone)
    net = model_lib.reparameterize_if_supported(net)
    wrapper = ExportWrapper(net).eval()
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["probs"],
        "dynamic_axes": {"input": {0: "batch"}, "probs": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    os.makedirs(os.path.dirname(os.path.abspath(onnx_fp32_path)), exist_ok=True)
    torch.onnx.export(wrapper, dummy_input, onnx_fp32_path, **export_kwargs)
    onnx.checker.check_model(onnx.load(onnx_fp32_path))

    # Critical ONNX graph optimization before static quantization
    quant_pre_process(onnx_fp32_path, onnx_prep_path, skip_symbolic_shape=True)
    onnx.checker.check_model(onnx.load(onnx_prep_path))
    print(f"[1/4] Exported & pre-processed FP32 ONNX ({meta['backbone']}, opset={opset_version}) -> {onnx_prep_path}")
    return meta


class StratifiedTrainCalibrationReader(CalibrationDataReader):
    """Zero-leakage class-stratified train-only calibration reader balanced across all Track B conditions."""

    def __init__(
        self,
        images_dir: str,
        train_csv: str,
        calib_samples: int = 900,
        img_size: int = 256,
        seed: int = 42,
    ) -> None:
        by_class: Dict[int, List[str]] = {c: [] for c in range(len(CLASS_NAMES))}
        with open(train_csv, "r", newline="") as f:
            for row in csv.DictReader(f):
                lbl = int(row["Label"])
                by_class[lbl].append(os.path.join(images_dir, row["Filename"].strip()))

        rng = np.random.default_rng(seed)
        per_class = max(1, calib_samples // len(CLASS_NAMES))
        chosen: List[Tuple[str, str, int]] = []
        idx_counter = 0
        for cls_idx in range(len(CLASS_NAMES)):
            pool = by_class[cls_idx]
            if not pool:
                continue
            take = min(per_class, len(pool))
            selected = rng.choice(len(pool), size=take, replace=False)
            for pos, i in enumerate(selected):
                cond = TRACK_B_CONDITIONS[pos % len(TRACK_B_CONDITIONS)]
                chosen.append((pool[int(i)], cond, idx_counter))
                idx_counter += 1

        rng.shuffle(chosen)
        self.chosen = chosen
        self.img_size = img_size
        self.resize = transforms.Resize((img_size, img_size))
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self._iter: Iterator[Dict[str, np.ndarray]] | None = None

    def _generate(self) -> Iterator[Dict[str, np.ndarray]]:
        total = len(self.chosen)
        for idx, (path, cond, sample_id) in enumerate(self.chosen, 1):
            with Image.open(path) as im:
                img = self.resize(im.convert("RGB"))
            img = apply_eval_condition(img, cond, sample_idx=sample_id, img_size=self.img_size)
            arr = self.to_tensor(img).unsqueeze(0).numpy().astype(np.float32)
            if idx % 100 == 0 or idx == total:
                print(f"  [Calibration] {idx}/{total} stratified samples processed...", flush=True)
            yield {"input": arr}

    def get_next(self) -> Dict[str, np.ndarray] | None:
        if self._iter is None:
            self._iter = self._generate()
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = self._generate()


def get_sensitive_nodes_to_exclude(onnx_path: str) -> List[str]:
    """Exclude final classification linear/Gemm head (and any SE gates) to preserve class boundaries."""
    model_proto = onnx.load(onnx_path)
    exclude: List[str] = []
    last_gemm_or_matmul = ""
    for node in model_proto.graph.node:
        if node.op_type in ("Gemm", "MatMul") and node.name:
            last_gemm_or_matmul = node.name
        identifiers = [node.name.lower()] + [inp.lower() for inp in node.input]
        if any(
            ("fc1" in item or "fc2" in item or "classifier" in item or "head.fc" in item or "se." in item)
            for item in identifiers
        ):
            if node.name:
                exclude.append(node.name)
    if last_gemm_or_matmul:
        exclude.append(last_gemm_or_matmul)
    return sorted(set(exclude))


def quantize_to_static_int8(
    onnx_prep_path: str,
    onnx_int8_path: str,
    images_dir: str,
    train_csv: str,
    calib_samples: int = 900,
    img_size: int = 256,
    quant_format: str = "QDQ",
    calibrate_method: str = "minmax",
    activation_type: str = "QUInt16",
    percentile: float = 99.99,
) -> int:
    exclude_nodes = get_sensitive_nodes_to_exclude(onnx_prep_path)
    reader = StratifiedTrainCalibrationReader(
        images_dir=images_dir,
        train_csv=train_csv,
        calib_samples=calib_samples,
        img_size=img_size,
    )
    atype_map = {
        "quint8": QuantType.QUInt8,
        "qint8": QuantType.QInt8,
        "quint16": QuantType.QUInt16,
        "qint16": QuantType.QInt16,
    }
    atype = atype_map[activation_type.lower()]
    # 16-bit activations (A16W8) require QDQ format in ONNX Runtime
    if atype in (QuantType.QUInt16, QuantType.QInt16):
        qfmt = QuantFormat.QDQ
    else:
        qfmt = QuantFormat.QOperator if quant_format.lower() == "qoperator" else QuantFormat.QDQ

    cm_low = calibrate_method.lower()
    if cm_low == "minmax":
        cmethod = CalibrationMethod.MinMax
    elif cm_low == "entropy":
        cmethod = CalibrationMethod.Entropy
    else:
        cmethod = CalibrationMethod.Percentile
    extra = {"Percentile": percentile} if cmethod == CalibrationMethod.Percentile else {}

    os.makedirs(os.path.dirname(os.path.abspath(onnx_int8_path)), exist_ok=True)
    quantize_static(
        model_input=onnx_prep_path,
        model_output=onnx_int8_path,
        calibration_data_reader=reader,
        quant_format=qfmt,
        activation_type=atype,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=cmethod,
        nodes_to_exclude=exclude_nodes,
        extra_options=extra,
    )
    onnx.checker.check_model(onnx.load(onnx_int8_path))
    size_mb = os.path.getsize(onnx_int8_path) / (1024.0 * 1024.0)
    print(
        f"[2/4] Quantized Static INT8-Weights ({qfmt.name}/{activation_type}/QInt8/{calibrate_method}) -> {onnx_int8_path} "
        f"| Size: {size_mb:.3f} MB | Excluded {len(exclude_nodes)} sensitive nodes"
    )
    return len(exclude_nodes)


def create_cpu_session(onnx_path: str, num_threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_onnx_condition(
    sess: ort.InferenceSession,
    images_dir: str,
    csv_path: str,
    condition: str = "clean",
    img_size: int = 256,
    batch_size: int = 32,
) -> Tuple[float, np.ndarray, np.ndarray, List[Dict[str, object]]]:
    ds = DeepWeedsDataset(images_dir, csv_path, mode=condition, img_size=img_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    input_name = sess.get_inputs()[0].name
    y_true_list, y_pred_list = [], []
    records: List[Dict[str, object]] = []
    idx_offset = 0

    for images, targets in loader:
        probs = sess.run(None, {input_name: images.numpy().astype(np.float32)})[0]
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        t_np = targets.numpy()
        y_true_list.append(t_np)
        y_pred_list.append(preds)
        if condition == "clean":
            for i in range(len(t_np)):
                fname = os.path.basename(ds.samples[idx_offset + i][0])
                p_idx = int(preds[i])
                t_idx = int(t_np[i])
                records.append({
                    "filename": fname,
                    "true_label": t_idx,
                    "true_class": CLASS_NAMES[t_idx],
                    "pred_label": p_idx,
                    "pred_class": CLASS_NAMES[p_idx],
                    "confidence": round(float(confs[i]), 5),
                })
        idx_offset += len(t_np)

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    macro_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return macro_f1, y_true, y_pred, records


def save_confusion_matrix_png(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for r in range(len(CLASS_NAMES)):
        for c in range(len(CLASS_NAMES)):
            val = cm_norm[r, c]
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=7, color="white" if val > 0.55 else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def benchmark_cpu(
    onnx_path: str,
    num_threads: int = 2,
    img_size: int = 256,
    warmup: int = 20,
    runs: int = 100,
) -> Dict[str, float]:
    """Measure exact file size, standalone ONNX-only Peak RSS (isolated subprocess), and batch=1 CPU latency."""
    import subprocess

    size_bytes = os.path.getsize(onnx_path)
    size_mb = round(size_bytes / (1024.0 * 1024.0), 3)

    bench_code = (
        "import json, os, resource, sys, time, tracemalloc\n"
        "import numpy as np, psutil, onnxruntime as ort\n"
        "onnx_path, threads, img_size, warmup, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])\n"
        "proc = psutil.Process(os.getpid())\n"
        "rss_before = proc.memory_info().rss / (1024.0 * 1024.0)\n"
        "tracemalloc.start()\n"
        "opts = ort.SessionOptions()\n"
        "opts.intra_op_num_threads = threads\n"
        "opts.inter_op_num_threads = 1\n"
        "opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL\n"
        "sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])\n"
        "inp = sess.get_inputs()[0].name\n"
        "x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)\n"
        "peak_rss = proc.memory_info().rss / (1024.0 * 1024.0)\n"
        "for _ in range(warmup):\n"
        "    sess.run(None, {inp: x})\n"
        "lat = []\n"
        "for _ in range(runs):\n"
        "    t0 = time.perf_counter()\n"
        "    sess.run(None, {inp: x})\n"
        "    lat.append((time.perf_counter() - t0) * 1000.0)\n"
        "    cur = proc.memory_info().rss / (1024.0 * 1024.0)\n"
        "    if cur > peak_rss: peak_rss = cur\n"
        "_, py_peak = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "arr = np.array(lat, dtype=np.float64)\n"
        "med, mean = float(np.median(arr)), float(np.mean(arr))\n"
        "print(json.dumps({\n"
        "    'median_latency_ms': round(med, 3),\n"
        "    'median_fps': round(1000.0 / max(med, 1e-6), 2),\n"
        "    'mean_latency_ms': round(mean, 3),\n"
        "    'mean_fps': round(1000.0 / max(mean, 1e-6), 2),\n"
        "    'min_latency_ms': round(float(np.min(arr)), 3),\n"
        "    'max_latency_ms': round(float(np.max(arr)), 3),\n"
        "    'p95_latency_ms': round(float(np.percentile(arr, 95)), 3),\n"
        "    'p99_latency_ms': round(float(np.percentile(arr, 99)), 3),\n"
        "    'peak_rss_mb': round(float(peak_rss), 3),\n"
        "    'process_rss_delta_mb': round(float(max(0.0, peak_rss - rss_before)), 3),\n"
        "    'peak_python_ram_mb': round(float(py_peak) / (1024.0 * 1024.0), 3),\n"
        "}))\n"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", bench_code, onnx_path, str(num_threads), str(img_size), str(warmup), str(runs)],
        text=True,
    )
    metrics = json.loads(out.strip().splitlines()[-1])
    return {
        "num_threads": num_threads,
        "model_size_bytes": int(size_bytes),
        "model_size_mb": size_mb,
        **metrics,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export <=10 MB Static INT8 ONNX and evaluate Track B.")
    p.add_argument("--weights", required=True)
    p.add_argument("--backbone", default=None)
    p.add_argument("--images-dir", default="../DeepWeeds/images")
    p.add_argument("--labels-dir", default="../DeepWeeds/labels")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output-dir", default="runs/track_b_v2")
    p.add_argument("--calib-samples", type=int, default=900)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=2)
    p.add_argument("--quant-format", choices=["QOperator", "QDQ"], default="QDQ")
    p.add_argument("--activation-type", choices=["QUInt16", "QInt16", "QUInt8", "QInt8"], default="QUInt16")
    p.add_argument("--calibrate-method", choices=["minmax", "percentile", "entropy"], default="minmax")
    p.add_argument("--percentile", type=float, default=99.99)
    p.add_argument("--max-size-mb", type=float, default=10.0)
    p.add_argument("--verify-fp32", action="store_true")
    p.add_argument("--bench-warmup", type=int, default=20)
    p.add_argument("--bench-runs", type=int, default=100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    test_csv = os.path.join(args.labels_dir, f"test_subset{args.subset}.csv")

    fp32_path = os.path.join(args.output_dir, "model_fp32.onnx")
    prep_path = os.path.join(args.output_dir, "model_fp32_prep.onnx")
    int8_path = os.path.join(args.output_dir, "model_int8_static.onnx")

    opset = 21 if args.activation_type.lower() in ("quint16", "qint16") else 17
    meta = export_fp32_onnx(
        args.weights,
        fp32_path,
        prep_path,
        img_size=args.img_size,
        backbone=args.backbone,
        opset_version=opset,
    )

    fp32_results: Dict[str, float] = {}
    if args.verify_fp32:
        fp32_sess = create_cpu_session(prep_path, num_threads=args.num_threads)
        for cond in EVAL_CONDITIONS:
            f1, _, _, _ = evaluate_onnx_condition(fp32_sess, args.images_dir, test_csv, condition=cond, img_size=args.img_size)
            fp32_results[cond] = round(f1, 3)
        tb = [fp32_results[c] for c in TRACK_B_CONDITIONS]
        fp32_results["robust_macro_f1"] = round(float(np.mean(tb)), 3)
        fp32_results["worst_condition_macro_f1"] = round(float(np.min(tb)), 3)
        print(f"[Check FP32 ONNX] {json.dumps(fp32_results)}")

    excluded_count = quantize_to_static_int8(
        onnx_prep_path=prep_path,
        onnx_int8_path=int8_path,
        images_dir=args.images_dir,
        train_csv=train_csv,
        calib_samples=args.calib_samples,
        img_size=args.img_size,
        quant_format=args.quant_format,
        calibrate_method=args.calibrate_method,
        activation_type=args.activation_type,
        percentile=args.percentile,
    )

    int8_size_mb = os.path.getsize(int8_path) / (1024.0 * 1024.0)
    if int8_size_mb > args.max_size_mb:
        raise RuntimeError(
            f"Quantized model size ({int8_size_mb:.3f} MB) exceeds --max-size-mb={args.max_size_mb:.2f} MB!"
        )

    print("[3/4] Evaluating Static INT8 ONNX across all Track B conditions...")
    sess = create_cpu_session(int8_path, num_threads=args.num_threads)
    int8_results: Dict[str, float] = {}
    clean_records: List[Dict[str, object]] = []
    report_blocks: List[str] = []

    for cond in EVAL_CONDITIONS:
        f1, yt, yp, recs = evaluate_onnx_condition(sess, args.images_dir, test_csv, condition=cond, img_size=args.img_size)
        int8_results[cond] = round(f1, 3)
        if cond == "clean":
            clean_records = recs
        if cond in ("clean", "compound"):
            report_blocks.append(
                f"=== Classification Report ({cond.upper()} - Static INT8) ===\n"
                + classification_report(
                    yt,
                    yp,
                    labels=list(range(len(CLASS_NAMES))),
                    target_names=CLASS_NAMES,
                    digits=4,
                    zero_division=0,
                )
            )
            save_confusion_matrix_png(
                yt,
                yp,
                f"Static INT8 Confusion Matrix ({cond})",
                os.path.join(args.output_dir, f"cm_{cond}_int8.png"),
            )

    tb_vals = [int8_results[c] for c in TRACK_B_CONDITIONS]
    int8_results["robust_macro_f1"] = round(float(np.mean(tb_vals)), 3)
    int8_results["worst_condition_macro_f1"] = round(float(np.min(tb_vals)), 3)

    if fp32_results and int8_results["robust_macro_f1"] < fp32_results["robust_macro_f1"] - 5.0:
        raise RuntimeError(
            f"Static quantized Robust Macro F1 ({int8_results['robust_macro_f1']:.3f}%) dropped >5 pts below "
            f"FP32 ({fp32_results['robust_macro_f1']:.3f}%)! Refusing to emit collapsed quantized model."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "classification_report_int8.txt"), "w") as f:
        f.write("\n".join(report_blocks))

    preds_path = os.path.join(args.output_dir, "predictions_track_b.csv")
    with open(preds_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "true_label", "true_class", "pred_label", "pred_class", "confidence"],
        )
        writer.writeheader()
        writer.writerows(clean_records)

    print("[4/4] Running CPU efficiency benchmark (Batch=1, true Peak RSS)...")
    bench = benchmark_cpu(
        int8_path,
        num_threads=args.num_threads,
        img_size=args.img_size,
        warmup=args.bench_warmup,
        runs=args.bench_runs,
    )

    report = {
        "backbone": meta.get("backbone", "unknown"),
        "onnx_model": int8_path,
        "quant_format": args.quant_format,
        "activation_type": args.activation_type,
        "weight_type": "QInt8",
        "calibrate_method": args.calibrate_method,
        "calib_samples": args.calib_samples,
        "excluded_nodes": excluded_count,
        "size_limit_mb": args.max_size_mb,
        "size_compliant": bench["model_size_mb"] <= args.max_size_mb,
        "test_clean_macro_f1": int8_results["clean"],
        "test_corrupted_macro_f1": int8_results["compound"],
        "test_robust_macro_f1": int8_results["robust_macro_f1"],
        "test_worst_condition_macro_f1": int8_results["worst_condition_macro_f1"],
        "per_condition_int8_macro_f1": int8_results,
        "per_condition_fp32_macro_f1": fp32_results,
        "efficiency": bench,
    }
    report_path = os.path.join(args.output_dir, "efficiency_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== TRACK B FINAL REPORT (<= 10 MB COMPLIANT) ===")
    print(json.dumps(report, indent=2))
    print(f"Saved predictions -> {preds_path}")


if __name__ == "__main__":
    main()
