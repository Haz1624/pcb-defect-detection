# Model Card — VisionInspect PCB Detector v1.0

## 1. Model Overview
- **Architecture:** Ultralytics YOLO11n (Nano) single-stage object detector
- **Input Resolution:** `640 x 640` RGB (aspect-ratio-preserving letterbox)
- **Target Classes (6):**
  1. `missing_hole`
  2. `mouse_bite`
  3. `open_circuit` *(Critical QA Defect)*
  4. `short_circuit` *(Critical QA Defect)*
  5. `spurious_copper`
  6. `missing_component` *(Critical QA Defect)*
- **Exported Production Formats:**
  - `best_fp32.onnx` (Opset 17, simplified graph — primary GPU/CPU serving artifact)
  - `best_int8.onnx` (Dynamic QUInt8 quantized — lightweight CPU/edge artifact)

---

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Automated Optical Inspection (AOI) pre-screening and real-time QA flagging on SMT/PCB manufacturing lines, engineering demonstrations, and MLOps benchmarking.
- **Out-of-Scope Use:** Safety-critical aerospace/medical board certification without human QA sign-off and domain-specific calibration on production camera imagery.

---

## 3. Training & Hardware Profile
- **Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM)
- **Precision:** Automatic Mixed Precision (AMP FP16) during CUDA training
- **Optimizer:** AdamW (`lr0=0.002`), Batch Size `8`, Seed `42`
- **Experiment Tracking:** Logged locally to MLflow (`mlruns/`) and summarized in `artifacts/models/training_report.json`.

---

## 4. Benchmark & Evaluation Results

### Architecture Progression (`v2.0` → `v3.0` → `v4.0 Production`)
| Release | Model | Dataset | Precision | Recall | **mAP@50** | mAP@50-95 | CUDA FPS |
|---|---|---|---:|---:|---:|---:|---:|
| `v2.0` | `YOLO11n` (2.6M) | 189 real PCBs | 79.1% | 48.4% | 50.2% | 38.0% | 92.0 |
| `v3.0` | `YOLO11n` (2.6M) | 5,209 real PCBs | 68.2% | 71.0% | 71.1% | 43.3% | 80.0 |
| **`v4.0`** | **`YOLO26s` (9.5M)** | **5,209 real PCBs** | **74.8%** | **78.5%** | **81.2%** | **48.2%** | **79.6** |

### `YOLO26s` Per-Class Validation Accuracy (687 Real Unseen Val Images, 734 Defects)
| Class | Precision | Recall | mAP@50 | mAP@50-95 | Val Instances |
|---|---:|---:|---:|---:|---:|
| **All Classes** | **74.8%** | **78.5%** | **81.2%** | **48.2%** | 734 |
| `insufficient_solder` | 82.8% | **98.4%** | **97.1%** | 60.1% | 187 |
| `shifted_component` | 74.2% | **93.5%** | **93.0%** | 63.4% | 31 |
| `missing_component` | **90.2%** | 86.6% | **92.1%** | 61.0% | 74 |
| `solder_bridge` | **93.3%** | 84.9% | **89.5%** | 51.7% | 181 |
| `excess_solder` | 82.7% | 82.9% | **87.0%** | 46.2% | 111 |
| `physical_damage` | 48.5% | 75.3% | **73.8%** | 33.5% | 15 |
| `solder_void` | 72.3% | 57.7% | 68.6% | 44.2% | 104 |
| `burn` | 54.1% | 48.4% | 48.6% | 25.7% | 31 |

### `YOLO26s` Hardware Inference Benchmark (Windows 11, 16-Core Intel CPU, RTX 3050 Ti 4 GB, 640x640, 40 Iterations)
| Runtime | Model | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch Ultralytics (CUDA) | `best.pt` | 19.38 | 12.57 | 12.53 | 13.26 | 13.95 | **79.56** |
| ONNX Runtime (CPU, FP32) | `best_fp32.onnx` | 36.40 | 60.29 | 61.44 | 66.08 | 66.61 | **16.59** |
| PyTorch Ultralytics (CPU) | `best.pt` | 19.38 | 78.23 | 79.25 | 84.97 | 85.20 | **12.78** |
| ONNX Runtime (CPU, INT8) | `best_int8.onnx` | **9.51** (-73.9%) | 96.77 | 97.26 | 105.97 | 108.16 | **10.33** |

**Systems Engineering Takeaways:**
- Upgrading from `YOLO11n` (2.6M) to **`YOLO26s` (9.5M)** boosted validation **mAP@50 by +10.1% (`71.1% -> 81.2%`)** while maintaining virtually identical GPU latency on RTX 3050 Ti (**79.6 FPS**, `13.26 ms` p95).
- **Dynamic INT8 quantization** compressed `YOLO26s` by **73.9%** (`36.40 MB -> 9.51 MB`) with <= 0.02 confidence delta on unseen test boards, enabling free global Edge-AI deployment within Cloudflare Workers' 25 MB static asset budget.

---

## 5. Known Limitations & Monitoring Plan
- **Domain Shift:** Models trained solely on synthetic PCB data must be fine-tuned on real factory camera feeds (e.g., PKU-Market-PCB or proprietary AOI captures) before live factory rollout.
- **Monitoring:** Production deployments scrape `/metrics` via Prometheus to track latency regressions, memory growth (`vision_inspect_process_memory_mb`), and sudden spikes in `FAIL` rate or specific defect classes (`vision_inspect_defects_detected_total`).
