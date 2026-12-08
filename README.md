# VisionInspect: PCB Defect Detection

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Workers-F38020?logo=cloudflare&logoColor=white)](https://vision-inspect-ai.haz1624.workers.dev/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Haz1624/pcb-defect-detection/blob/main/notebooks/train_yolo26s_colab.ipynb)
[![Model](https://img.shields.io/badge/Model-YOLO26s%20v5.0%20INT8%20(92.3%25%20mAP%4050)-10B981)](docs/MODEL_CARD.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)](src/vision_inspect/api/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%7C%20CPU%20%7C%20WASM-005CED)](src/vision_inspect/inference/engine.py)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

**Live app:** [vision-inspect-ai.haz1624.workers.dev](https://vision-inspect-ai.haz1624.workers.dev/)

VisionInspect is a PCB defect detection web app and inference pipeline built with PyTorch (`YOLO26s`), ONNX Runtime, FastAPI, and Cloudflare Workers. It detects 9 common solder and assembly defects on populated circuit boards (`insufficient_solder`, `excess_solder`, `solder_bridge`, `solder_void`, `missing_component`, `shifted_component`, `burn`, `physical_damage`, and `oxidation`).

The live demo runs a quantized **9.51 MB INT8 ONNX** model directly inside the browser using ONNX Runtime Web, so there is no GPU server cost and uploaded PCB photos never leave your device. You can upload a board photo, use your phone or laptop camera (capture or ~2 FPS live scan), click any of the 30 built-in test boards, or run a 30-board batch and export the audit log as CSV.

---

## Screenshots (`v5.0`, Desktop & Mobile)

| Desktop (`1920×1080`, Dark Mode) | Mobile PWA (`390×844`, Dark Mode) |
|---|---|
| ![VisionInspect Desktop Console](docs/screenshots/desktop_dark.png) | <img src="docs/screenshots/mobile_dark.png" alt="VisionInspect Mobile PWA" width="280" /> |

### Sample `v5.0` INT8 Detections Across Defect Classes
![YOLO26s v5.0 Real PCB Detections](docs/screenshots/pcb_detections_showcase.jpg)

---

## How It Works

```mermaid
flowchart LR
    subgraph Dev["1. Data & Training"]
        DATA["3 Cleaned PCB Datasets<br/>(4,957 Train · 9 Classes)"] --> TRAIN["PyTorch / YOLO26s v5.0<br/>(RTX 3050 Ti · AMP FP16)"]
        TRAIN --> MLFLOW["MLflow SQLite + Val Check<br/>(v5.0 92.3% Promoted)"]
        TRAIN --> PT["best.pt (19.4 MB)"]
    end

    subgraph Opt["2. Export & Quantization"]
        PT --> EXPORT["ONNX Opset 17 + onnxslim<br/>+ Dynamic INT8"]
        EXPORT --> FP32["best_fp32.onnx (36.4 MB)"]
        EXPORT --> INT8["best_int8.onnx (9.51 MB, -73.9%)"]
        FP32 --> BENCH["CUDA vs CPU vs WASM<br/>Latency Benchmarks"]
        INT8 --> BENCH
    end

    subgraph Prod["3. Deployment"]
        INT8 --> CF["Cloudflare Workers PWA<br/>(In-Browser ONNX Runtime · $0/mo)"]
        INT8 --> API["FastAPI + Docker<br/>(ONNX Runtime + Prometheus)"]
        CF --> UI["QA Dashboard<br/>(Camera, Dark Mode, 30-Board Batch, CSV)"]
        API --> UI
    end
```

---

## What I Built & Learned

- **Cleaning the data mattered more than tuning hyperparameters.** In `v4.0` (`81.2%` mAP@50), I noticed false passes on dark images. Auditing the raw `ParsaVictor` dataset revealed **1,302 pitch-black empty fixture frames** (making up 63% of `val` and 62% of `test`). Filtering those out, merging two compatible populated-PCB datasets (`keremberke` and `KeenForgeAI/PCB_AoI_KubeEdge-corrected`), and oversampling rare classes inside `train` only pushed validation **mAP@50 to 92.3%** (`91.4%` precision, `85.9%` recall) on the same 4 GB RTX 3050 Ti.
- **Not every experiment should be shipped (`v6.0` audit).** I tested fine-tuning at `800×800` with `5×` burn and `3×` oxidation oversampling. Box tightness improved slightly (`mAP@50-95` `58.9%` -> `59.3%`, `solder_bridge` `93.7%`, `shifted_component` `100%`), but heavy oversampling overfit the small classes (`physical_damage` dropped 19.1%, `burn` dropped 3.0%) and slowed inference by 1.5x. I kept `v5.0` live and archived the `v6.0` numbers in [`artifacts/models/v6_training_report.json`](artifacts/models/v6_training_report.json).
- **Dynamic INT8 quantization + WebGPU check.** Quantizing `best_fp32.onnx` (`36.4 MB`) to `best_int8.onnx` (`9.51 MB`, -73.9%) kept the model well under Cloudflare Workers' 25 MB file limit. Testing `ort.webgpu.min.js` in a real browser showed that Dynamic INT8 ops caused GPU/CPU fallback copies (~8s per frame), so the app runs a startup warmup check (`< 350 ms`) and automatically selects `ONNX WASM` (~530 ms/frame, ~2 FPS) instead.
- **Two deployment targets, one codebase.**
  - `cloudflare-app/` serves the offline-capable PWA (`manifest.webmanifest`, `sw.js`, icons, 30 verified test boards, and the 9.51 MB ONNX file) at $0/month.
  - `src/vision_inspect/` runs a lean Dockerized FastAPI server (`onnxruntime`, `opencv-python-headless`, `numpy`, no PyTorch) with Prometheus `/metrics`, `/docs`, and 14 `pytest` tests in GitHub Actions CI.
- **Usable on desktop, laptop, and phone.** Supports drag-and-drop upload, keyboard shortcuts (`U` upload, `Space` next sample, `A` toggle Annotated/Raw), dark and light mode, rear camera inspection, a collapsible threshold sheet on phones, and CSV export.

Project notes and specs are in [`docs/`](docs/):
[Project Charter](docs/PROJECT_CHARTER.md) · [Architecture](docs/ARCHITECTURE.md) · [Sprint Roadmap](docs/SPRINT_ROADMAP.md) · [Model Card](docs/MODEL_CARD.md) · [Deployment & UAT](docs/DEPLOYMENT_AND_UAT.md)

---

## Model Results & Benchmarks (RTX 3050 Ti)

All versions below are evaluated apples-to-apples on the **687-board validation set (734 labeled defects)** from [`ParsaVictor/pcb-solder-defect-detection`](https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection).

### Version History
| Release | Model | Dataset & Input | Peak VRAM | Precision | Recall | **mAP@50** | mAP@50-95 | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `v2.0` | `YOLO11n` (2.6M) | 189 real PCBs, `640px` | 1.55 GB | 79.1% | 48.4% | 50.2% | 38.0% | Baseline |
| `v3.0` | `YOLO11n` (2.6M) | 5,209 real PCBs, `640px` | 1.58 GB | 68.2% | 71.0% | 71.1% | 43.3% | Replaced |
| `v4.0` | `YOLO26s` (9.5M) | 5,209 real PCBs (raw), `640px` | 1.98 GB | 74.8% | 78.5% | 81.2% | 48.2% | Replaced |
| **`v5.0`** | **`YOLO26s` (9.5M)** | **3-dataset clean + balanced (`4,957` train), `640px`** | **1.96 GB** | **91.4%** | **85.9%** | **92.3%** | **58.9%** | **Live** |
| `v6.0` | `YOLO26s` (9.5M) | 3-dataset `burn`×5 / `ox`×3, `800px` | 2.07 GB | 90.0% | 85.4% | 89.8% | **59.3%** | Not deployed |

### `v5.0` Per-Class mAP@50 (687-Board Validation)
- `shifted_component`: **99.7%** (100% precision, 96.5% recall)
- `insufficient_solder`: **97.3%** (96.8% recall)
- `solder_void`: **97.2%** (+28.6% vs `v4.0`)
- `physical_damage`: **96.9%** (+23.1% vs `v4.0`)
- `missing_component`: **95.0%** (100% precision)
- `solder_bridge`: **91.1%** (93.9% precision)
- `excess_solder`: **90.0%** (97.0% precision)
- `burn`: **70.8%** (+22.2% vs `v4.0`)

### Training Curves & Confusion Matrix (`v5.0`)
| Training & Validation Curves (50 Epochs) | Normalized Confusion Matrix |
|---|---|
| ![YOLO26s v5.0 Training Curves](docs/screenshots/v5_training_curves.png) | ![YOLO26s v5.0 Confusion Matrix](docs/screenshots/v5_confusion_matrix.png) |

### Runtime Speed (`YOLO26s`, `640×640`, 40 runs on RTX 3050 Ti + 16-Core Intel CPU)
| Runtime | Artifact | Size | Mean | p50 | p95 | FPS |
|---|---|---:|---:|---:|---:|---:|
| PyTorch (CUDA) | `best.pt` | 19.38 MB | 12.6 ms | 12.5 ms | 13.3 ms | **79.6** |
| ONNX Runtime (CPU, FP32) | `best_fp32.onnx` | 36.40 MB | 60.3 ms | 61.4 ms | 66.1 ms | **16.6** |
| PyTorch (CPU) | `best.pt` | 19.38 MB | 78.2 ms | 79.3 ms | 85.0 ms | **12.8** |
| ONNX Runtime (CPU, INT8) | `best_int8.onnx` | **9.51 MB** | 96.8 ms | 97.3 ms | 106.0 ms | **10.3** |
| Browser ONNX Web (WASM) | `yolo26s_int8.onnx` | **9.51 MB** | ~530 ms | ~528 ms | ~610 ms | **~1.9** |

---

## Running It Yourself

### 1. Local Setup (Python 3.12+)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# For NVIDIA GPU training
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[train,gpu,dev]"
```
For CPU serving and tests only, run `pip install -e ".[dev]"`.

### 2. Train on Colab or Kaggle (Free GPU)
- **Colab (T4 GPU):** Open [`notebooks/train_yolo26s_colab.ipynb`](https://colab.research.google.com/github/Haz1624/pcb-defect-detection/blob/main/notebooks/train_yolo26s_colab.ipynb), set `Runtime -> Change runtime type -> T4 GPU`, and click **Run all**. Checkpoints and the exported INT8 ONNX save to Google Drive.
- **Kaggle (T4 x2):** Import [`notebooks/train_yolo26s_kaggle.ipynb`](notebooks/train_yolo26s_kaggle.ipynb), turn on **GPU T4 x2** and **Internet**, and run all cells.

### 3. Train, Export & Benchmark Locally
```powershell
# 1. Download, clean dark frames, and merge the 3 PCB datasets
python -m vision_inspect.data.prepare_v5_colab_dataset --output-dir data/pcb_v5_merged --cache-dir data

# 2. Train YOLO26s (safe for 4 GB VRAM GPUs)
python -m vision_inspect.training.train --model yolo26s.pt --data data/pcb_v5_merged/data.yaml --epochs 50 --batch 6

# 3. Export ONNX FP32 and Dynamic INT8
python -m vision_inspect.optimization.export_onnx

# 4. Run latency benchmarks
python -m vision_inspect.optimization.benchmark --iterations 40
```

### 4. Deploy to Cloudflare Workers
```powershell
Copy-Item artifacts\models\best_int8.onnx cloudflare-app\public\models\yolo26s_int8.onnx -Force
cd cloudflare-app
npm install
cf deploy
```

### 5. Run FastAPI, Docker, or Tests
```powershell
# FastAPI server + dashboard at http://127.0.0.1:8000
uvicorn vision_inspect.api.main:app --host 127.0.0.1 --port 8000

# Docker + Prometheus stack
docker compose up --build -d

# Lint & tests
ruff check src tests
pytest -v
```

---

## Repo Layout

```
pcb-defect-detection/
├── artifacts/
│   ├── models/               # Deployed YOLO26s INT8 ONNX (9.51 MB) and training/export JSON reports
│   └── samples/              # 30 real held-out PCB test photos (22 FAIL + 8 PASS)
├── cloudflare-app/           # Cloudflare Workers offline PWA (in-browser ONNX Runtime Web)
│   ├── cloudflare.config.ts  # Workers static assets + observability config
│   ├── src/index.ts          # Edge JSON endpoints (/api/health, /api/model/info, /api/real-samples)
│   ├── index.html            # Responsive QA console (camera, dark mode, 30-board batch, shortcuts)
│   └── public/               # Static model, 30 samples, manifest.webmanifest, sw.js, icons
├── configs/                  # Training and serving YAML configs
├── docs/                     # Project charter, architecture, sprint roadmap, model card, UAT, screenshots
├── monitoring/               # Prometheus scrape config
├── notebooks/                # Colab and Kaggle T4x2 training + INT8 export notebooks
├── scripts/                  # Pipeline helper scripts
├── src/vision_inspect/
│   ├── data/                 # v5.0 dataset cleaner/merger, Hugging Face loaders, synthetic generator
│   ├── training/             # YOLO trainer + MLflow SQLite logging
│   ├── optimization/         # ONNX FP32/INT8 exporter + hardware benchmark suite
│   ├── inference/            # Pure ONNX Runtime engine (letterbox, NMS, QA gate) + visualizer
│   └── api/                  # FastAPI server, Prometheus metrics, and local QA dashboard
├── tests/                    # 14 pytest tests (API, inference engine, dataset cleaning)
├── Dockerfile                # Lean ONNX-only production container
├── docker-compose.yml        # FastAPI + Prometheus stack
└── .github/workflows/ci.yml  # GitHub Actions CI (ruff, pytest, Docker build)
```
