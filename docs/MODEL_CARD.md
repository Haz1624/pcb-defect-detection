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

### Validation Accuracy (5,209-Image Real PCB Solder & Assembly Dataset — `ParsaVictor/pcb-solder-defect-detection`, RTX 3050 Ti)
| Metric / Class | Precision | Recall | mAP@50 | mAP@50-95 | Val Instances |
|---|---:|---:|---:|---:|---:|
| **All Classes (687 real val images)** | **68.2%** | **71.0%** | **71.1%** | **43.3%** | 734 |
| `insufficient_solder` | 86.1% | **98.9%** | **97.4%** | 58.3% | 187 |
| `missing_component` | 81.3% | 86.5% | **91.5%** | 63.2% | 74 |
| `solder_bridge` | 85.8% | 84.5% | **87.9%** | 51.6% | 181 |
| `excess_solder` | 77.6% | 80.2% | **83.7%** | 44.4% | 111 |
| `shifted_component` | 82.4% | 87.1% | **82.8%** | 57.5% | 31 |
| `solder_void` | 74.5% | 58.7% | 69.1% | 41.7% | 104 |
| `physical_damage` | 34.2% | 33.3% | 36.4% | 16.0% | 15 |
| `burn` | 23.4% | 38.7% | 20.3% | 13.5% | 31 |

*Training progression:* Scaling from 128 real images (`v2.0`) to 3,836 real training images (`v3.0`, 30 epochs, 1,528s on RTX 3050 Ti, `1.58 GB` peak VRAM, logged in MLflow SQLite) boosted overall validation **mAP@50 by +20.9% (`50.2% -> 71.1%`)** and **Recall by +22.6% (`48.4% -> 71.0%`)**.

### Hardware Inference Benchmark (Windows 11, 16-Core Intel CPU, RTX 3050 Ti 4 GB, 640x640, 40 Iterations)
| Runtime | Model | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch Ultralytics (CUDA) | `best.pt` | 5.25 | 12.50 | 12.49 | 17.31 | 19.69 | **80.03** |
| ONNX Runtime (CPU, FP32) | `best_fp32.onnx` | 10.18 | 30.78 | 31.04 | 34.08 | 41.51 | **32.49** |
| PyTorch Ultralytics (CPU) | `best.pt` | 5.25 | 41.40 | 41.48 | 45.64 | 46.61 | **24.16** |
| ONNX Runtime (CPU, INT8) | `best_int8.onnx` | **2.89** (-71.6%) | 59.04 | 58.18 | 67.68 | 78.36 | **16.94** |

**Systems Engineering Takeaways:**
- Exporting to pure **ONNX Runtime FP32 (CPU)** improved CPU throughput by **+34.5%** (`24.16 -> 32.49 FPS`) and reduced p95 latency by **25.3%** (`45.64 ms -> 34.08 ms`) while eliminating PyTorch from the serving container.
- **Dynamic INT8 quantization** reduced artifact size by **71.6%** (`10.18 MB -> 2.89 MB`) for flash-constrained edge storage, while exposing dynamic dequantization overhead on x86 conv layers — demonstrating why empirical hardware profiling guides runtime selection (`best_fp32.onnx` selected for latency-critical CPU serving).

---

## 5. Known Limitations & Monitoring Plan
- **Domain Shift:** Models trained solely on synthetic PCB data must be fine-tuned on real factory camera feeds (e.g., PKU-Market-PCB or proprietary AOI captures) before live factory rollout.
- **Monitoring:** Production deployments scrape `/metrics` via Prometheus to track latency regressions, memory growth (`vision_inspect_process_memory_mb`), and sudden spikes in `FAIL` rate or specific defect classes (`vision_inspect_defects_detected_total`).
