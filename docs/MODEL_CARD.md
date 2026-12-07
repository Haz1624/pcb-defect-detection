# Model Card — VisionInspect PCB Detector (`v5.0` Production)

## 1. Model Overview
- **Release:** `5.0.0-yolo26s-int8` (Live Production on Cloudflare Workers Edge-AI PWA & FastAPI)
- **Architecture:** Ultralytics **YOLO26s** single-stage object detector (`9.47M` parameters, `120` fused layers, `20.8 GFLOPs`)
- **Input Resolution:** `640 × 640` RGB (aspect-ratio-preserving letterbox with `114` gray border)
- **Target Classes (9 Industrial Solder & Assembly Defect Classes):**
  1. `insufficient_solder` *(Critical QA Defect)*
  2. `excess_solder`
  3. `solder_bridge` *(Critical QA Defect)*
  4. `solder_void`
  5. `missing_component` *(Critical QA Defect)*
  6. `shifted_component`
  7. `burn` *(Critical QA Defect)*
  8. `physical_damage` *(Critical QA Defect)*
  9. `oxidation`
- **Exported Production Artifacts:**
  - `artifacts/models/best_int8.onnx` / `cloudflare-app/public/models/yolo26s_int8.onnx` (**`9.51 MB`**, Dynamic `QUInt8`, `-73.9%` vs. FP32 — primary Cloudflare Workers Edge-AI PWA & lean CPU serving artifact)
  - `artifacts/models/best_fp32.onnx` (`36.40 MB`, Opset 17, simplified graph via `onnxslim` — high-throughput GPU/CPU server artifact)
  - `artifacts/models/best.pt` (`19.38 MB` PyTorch checkpoint)

---

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Automated Optical Inspection (AOI) pre-screening, live camera / mobile PWA inspection, real-time QA PASS/FAIL gating on populated SMT/PCB lines, and end-to-end MLOps benchmarking.
- **Out-of-Scope Use:** Safety-critical aerospace, automotive, or medical PCB certification without human QA sign-off and domain-specific calibration on production line lighting and optics.

---

## 3. Data-Centric Engineering & Training Profile (`v5.0`)
- **Merged & Cleaned Corpus (`src/vision_inspect/data/prepare_v5_colab_dataset.py`):**
  - **Base:** `ParsaVictor/pcb-solder-defect-detection` (5,209 real PCB photos) — automatically stripped **1,302 pitch-black/corrupt empty fixture frames** (`mean_luma < 24`, 0 labels, which previously made up 63% of `val` and 62% of `test`), retaining 3,907 clean boards.
  - **Auxiliary 1:** `keremberke/pcb-defect-segmentation` (+189 real populated PCBs mapped cleanly into `insufficient_solder`, `solder_bridge`, `shifted_component`, and `physical_damage`).
  - **Auxiliary 2:** `KeenForgeAI/PCB_AoI_KubeEdge-corrected` (+233 core industrial PCBA AOI tiles / 1,011 boxes mapped into `insufficient_solder` and `solder_bridge`).
  - **Balancing & Validation Coverage:** Stratified 14 `oxidation` boards into `val` so all 9 classes evaluate cleanly; applied leak-free **train-only** minority oversampling (`burn` ×3, `shifted_component` ×2, `solder_void` ×2, `physical_damage` ×2), yielding **4,957 train images (17,474 boxes)**, **314 clean val images (1,041 boxes)**, and **350 clean test images (1,065 boxes)**.
- **Training Hardware & Recipe:**
  - **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM, **`1.96 GB` peak VRAM**)
  - **Schedule:** `50` epochs (`patience=15`), `AMP FP16`, `batch=6`, `cos_lr=True`, camera-ready augmentations (`degrees=15.0`, `hsv_h=0.02`, `hsv_s=0.6`, `hsv_v=0.45`, `flipud=0.25`, `mosaic=1.0`, `mixup=0.1`, `close_mosaic=10`)
  - **Reproducibility:** Tracked locally via MLflow SQLite + archived JSON reports (`artifacts/models/v5_training_report.json`, `artifacts/models/v6_training_report.json`), plus one-click Google Colab (`notebooks/train_yolo26s_colab.ipynb`) and Kaggle T4×2 (`notebooks/train_yolo26s_kaggle.ipynb`) notebooks.

---

## 4. Benchmark & Evaluation Results

### Architecture & Data Progression (`v2.0` → `v3.0` → `v4.0` → `v5.0 Production` · `v6.0` Audited)
Evaluated apples-to-apples on the **687-board held-out real PCB validation benchmark (734 labeled defects)**:

| Release | Model | Dataset & Resolution | Peak VRAM | Precision | Recall | **mAP@50** | mAP@50-95 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `v2.0` | `YOLO11n` (2.6M) | 189 real PCBs · `640px` | 1.55 GB | 79.1% | 48.4% | 50.2% | 38.0% | Baseline |
| `v3.0` | `YOLO11n` (2.6M) | 5,209 real PCBs · `640px` | 1.58 GB | 68.2% | 71.0% | 71.1% | 43.3% | Superseded |
| `v4.0` | `YOLO26s` (9.5M) | 5,209 real PCBs (raw) · `640px` | 1.98 GB | 74.8% | 78.5% | 81.2% | 48.2% | Superseded |
| **`v5.0`** | **`YOLO26s` (9.5M)** | **3-dataset clean + balanced (`4,957` train) · `640px`** | **1.96 GB** | **91.4%** | **85.9%** | **92.3% (+11.1%)** | **58.9%** | **Live Production** |
| `v6.0` | `YOLO26s` (9.5M) | 3-dataset `burn`×5/`ox`×3 · `800px` | 2.07 GB | 90.0% | 85.4% | 89.8% | **59.3%** | Held back *(promotion gate)* |

*(On the harder 9-class `v5.0` merged clean validation set including `oxidation`, `keremberke`, and `KubeEdge AOI`, `v5.0` achieved **81.6% mAP@50**, **80.5% Precision**, **75.6% Recall**, and **50.8% mAP@50-95**.)*

### `YOLO26s v5.0` Per-Class Validation Accuracy (687 Real Validation Boards, 734 Defects)
| Class | Precision | Recall | **mAP@50** | mAP@50-95 | Delta vs. `v4.0` | Val Instances |
|---|---:|---:|---:|---:|---:|---:|
| **All Classes** | **91.4%** | **85.9%** | **92.3%** | **58.9%** | **+11.1%** | 734 |
| `shifted_component` | **100.0%** | **96.5%** | **99.7%** | 74.7% | +6.7% | 31 |
| `insufficient_solder` | 94.5% | **96.8%** | **97.3%** | 60.6% | +0.2% | 187 |
| `solder_void` | 89.0% | 95.2% | **97.2%** | 64.3% | **+28.6%** | 104 |
| `physical_damage` | 86.9% | 86.7% | **96.9%** | 47.1% | **+23.1%** | 15 |
| `missing_component` | **100.0%** | 86.8% | **95.0%** | 67.4% | +2.9% | 74 |
| `solder_bridge` | 93.9% | 83.4% | **91.1%** | 55.0% | +1.6% | 181 |
| `excess_solder` | 97.0% | 80.2% | **90.0%** | 48.6% | +3.0% | 111 |
| `burn` | 70.2% | 61.3% | **70.8%** | 53.8% | **+22.2%** | 31 |

### MLOps Promotion Gate Audit (`v6.0` `800×800` Experiment)
- **What improved:** Higher `800×800` resolution tightened boxes (`mAP@50-95` `58.9% -> 59.3%` on 687-board val; `50.8% -> 51.6%` on 9-class val) and boosted fine solder defects (`shifted_component` `100.0%`, `solder_bridge` `93.7%`, `excess_solder` `91.8%`).
- **Why it was held back:** Aggressive `5×` burn and `3×` oxidation duplication caused overfitting on small classes (`physical_damage` `96.9% -> 77.8%`, `burn` `70.8% -> 67.8%`) while increasing CUDA inference latency by `1.52×` (`9.6 ms -> 14.6 ms`) and cutting browser WASM throughput.
- **Decision:** Keep **`v5.0`** (`92.3% mAP@50`, `640×640`) live in production; archive `v6.0` metrics in `artifacts/models/v6_training_report.json`.

### `YOLO26s` Hardware Inference Benchmark (Windows 11, 16-Core Intel CPU, RTX 3050 Ti 4 GB, `640×640`)
| Runtime | Model | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|---:|---:|
| PyTorch Ultralytics (CUDA) | `best.pt` | 19.38 | 12.57 | 12.53 | 13.26 | **79.56** |
| ONNX Runtime (CPU, FP32) | `best_fp32.onnx` | 36.40 | 60.29 | 61.44 | 66.08 | **16.59** |
| PyTorch Ultralytics (CPU) | `best.pt` | 19.38 | 78.23 | 79.25 | 84.97 | **12.78** |
| ONNX Runtime (CPU, INT8) | `best_int8.onnx` | **9.51** (-73.9%) | 96.77 | 97.26 | 105.97 | **10.33** |
| Browser ONNX Runtime Web (WASM) | `yolo26s_int8.onnx` | **9.51** | ~530 | ~528 | ~610 | **~1.8–2.0** *(Cloudflare Edge PWA)* |

---

## 5. Known Limitations & Monitoring Plan
- **Rare-Class Data Ceiling (`burn`, `oxidation`):** Further gains beyond `92.3%` require *net-new* labeled `burn`, `oxidation`, and real phone-camera PCB imagery rather than additional oversampling of existing photos.
- **Optical & Lighting Sensitivity:** Live camera inspection requires steady overhead lighting and macro/close-up framing (8–15 cm parallel to the board) to resolve fine 0402/QFP solder joints.
- **Monitoring:**
  - **Cloudflare Edge:** Structured JSON request logging and Workers observability traces enabled in `cloudflare-app/cloudflare.config.ts`.
  - **FastAPI Server:** Prometheus scrapes `/metrics` for latency histograms, process RSS (`vision_inspect_process_memory_mb`), and per-class defect rate drift (`vision_inspect_defects_detected_total`).
