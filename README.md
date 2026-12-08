# WeedDetect-AI 2026 — Track B Final Submission (<= 10 MB Static Quantized ONNX)

Compact edge weed-detection classifier for **DeepWeeds (9 classes)** built for **WeedDetect-AI 2026 Track B**.

## Method Overview

- **Student Architecture**: `mobilenetv4_conv_medium.e500_r256_in1k` (native `256x256` RGB input, pure ReLU convolutions).
- **Teacher Ensemble (Training Only)**: Dual CNN + ViT ensemble (`convnext_base.fb_in22k_ft_in1k` + `swinv2_base_window8_256.ms_in1k`) trained on clean data with Mixup/CutMix, warmup + cosine schedule, and Model EMA.
- **Clean-to-Corrupted Knowledge Distillation**: Paired geometric crops feed clean pixels to the frozen teachers and degraded pixels to the student, optimizing **Logit KL Divergence + Penultimate Feature Cosine Distillation** with tempered square-root class weights (`N_c^-0.5`) to prevent weed false positives on `Negative` background frames.
- **Domain-Safe Preprocessing (`src/dataset.py`)**: Reflection-padded 180° rotation before `RandomResizedCrop` (zero black corner wedges), balanced training corruptions (35% clean / 45% single-condition / 20% moderate compound including directional motion blur, box blur, Poisson/shot noise, gamma, and scale/crop), and `RandomErasing(p=0.15)`.
- **Zero-Cost Post-Hoc Bias Fusion**: A 9-class Macro-F1 logit bias vector tuned on validation is fused directly into `classifier.bias` before ONNX export (zero latency or size overhead).
- **Static Quantization (`src/export_static_int8.py`)**: `quant_pre_process` followed by `QDQ` static quantization (`QUInt16` activations, per-channel `QInt8` weights, `minmax` calibration on 900 class-stratified train-only samples across all Track B conditions), keeping the final classifier head in FP32 (`excluded_nodes: 2`).

## Declared Pretrained Weights (Competition Rule 4)

All pretrained weights were loaded from `timm`:
- **Student**: `mobilenetv4_conv_medium.e500_r256_in1k` (ImageNet-1k)
- **Teachers (training-only)**: `convnext_base.fb_in22k_ft_in1k` (ImageNet-22k fine-tuned on 1k), `swinv2_base_window8_256.ms_in1k` (ImageNet-1k)

## Final Verified Results (`test_subset0`, 3,507 images)

| Metric | FP32 ONNX | Static Quantized ONNX (`QDQ`, `QUInt16`/`QInt8`) |
| :--- | :---: | :---: |
| **Model Weights Size** | — | **8.743 MB** (`9,167,414` bytes, `<= 10.0 MB` compliant) |
| **Median CPU Latency (Batch=1, 2 Threads)** | — | **40.253 ms** (**24.84 FPS**) |
| **Mean / P95 / P99 Latency** | — | `40.266` / `40.599` / `40.810` ms |
| **Peak Process Memory (RSS)** | — | **91.762 MB** (`+42.402 MB` delta) |
| **Clean Macro F1** | 95.961% | **95.831%** |
| **Brightness / Contrast Macro F1** | 94.068% | **93.912%** |
| **Blur Macro F1** | 94.760% | **94.805%** |
| **JPEG Macro F1** | 94.762% | **94.795%** |
| **Noise Macro F1** | 95.447% | **95.462%** |
| **Scale / Crop Macro F1** | 96.231% | **96.368%** |
| **Track B Robust Macro F1 (6-Condition Mean)** | 95.205% | **95.195%** (`-0.010` pt vs. FP32) |
| **Worst-Condition Macro F1 (Tie-Breaker 1)** | 94.068% | **93.912%** |
| **Compound Stress-Test Macro F1** | 82.470% | **82.521%** |

## Repository Contents

| Path | Description |
| :--- | :--- |
| `model_int8_static.onnx` | Final `<= 10 MB` static quantized ONNX model (`QDQ`, `QUInt16`/`QInt8`, opset 21). |
| `submission_track_b.csv` | Verified Track B test probability predictions (`3,507` rows, 0 NaNs, row sums = 1.0). |
| `predictions_track_b.csv` | Human-readable per-image predictions, ground-truth labels, and confidences. |
| `efficiency_report.pdf` | Standalone Track B CPU efficiency and per-condition robustness report. |
| `efficiency_report.json` | Machine-readable latency, Peak RSS, size, and per-condition Macro F1 metrics. |
| `metrics.json` | Full training history (80 student epochs), hyperparameters, and bias-fusion delta. |
| `classification_report_int8.txt` | Per-class precision, recall, and F1 on clean and compound test splits. |
| `cm_clean_int8.png` / `cm_compound_int8.png` | Confusion matrices for the quantized ONNX model. |
| `src/` | Reproducible training, quantization/benchmarking, and submission scripts (`dataset.py`, `model.py`, `train_kd.py`, `export_static_int8.py`, `generate_submission_and_pdf.py`, `requirements.txt`). |
| `Copy_of_TrackB_Improved_Colab_Fixed.ipynb` | End-to-end Google Colab notebook used to train, quantize, and verify the submission. |

## How to Reproduce

```bash
pip install -r src/requirements.txt

# 1. Train teacher ensemble + Clean-to-Corrupted KD student + logit bias fusion
python3 src/train_kd.py \
  --images-dir /path/to/DeepWeeds/images \
  --labels-dir /path/to/DeepWeeds/labels \
  --subset 0 \
  --output-dir runs/track_b_v2 \
  --teacher-backbones convnext_base.fb_in22k_ft_in1k swinv2_base_window8_256.ms_in1k \
  --student-backbone mobilenetv4_conv_medium.e500_r256_in1k \
  --teacher-epochs 28 \
  --student-epochs 80 \
  --batch-size 64 \
  --resume

# 2. Quantize (quant_pre_process + 900 stratified train samples) & benchmark CPU latency/RSS
python3 src/export_static_int8.py \
  --weights runs/track_b_v2/best_model_fused.pth \
  --images-dir /path/to/DeepWeeds/images \
  --labels-dir /path/to/DeepWeeds/labels \
  --subset 0 \
  --output-dir runs/track_b_v2 \
  --calib-samples 900 \
  --quant-format QDQ \
  --calibrate-method minmax \
  --max-size-mb 10.0 \
  --num-threads 2 \
  --verify-fp32

# 3. Generate verified Track B submission CSV & Efficiency Report PDF
python3 src/generate_submission_and_pdf.py \
  --output-dir runs/track_b_v2 \
  --images-dir /path/to/DeepWeeds/images \
  --test-csv /path/to/DeepWeeds/labels/test_subset0.csv
```
