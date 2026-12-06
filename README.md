# VisionInspect AI — End-to-End Industrial PCB Defect Detection & Edge-AI MLOps Platform

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Edge-F38020?logo=cloudflare&logoColor=white)](https://vision-inspect-ai.haz1624.workers.dev/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Haz1624/pcb-defect-detection/blob/main/notebooks/train_yolo26s_colab.ipynb)
[![Model](https://img.shields.io/badge/Model-YOLO26s%20v5.0%20INT8%20(92.3%25%20mAP%4050)-10B981)](docs/MODEL_CARD.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)](src/vision_inspect/api/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%7C%20CPU%20%7C%20WASM-005CED)](src/vision_inspect/inference/engine.py)
[![Docker](https://img.shields.io/badge/Docker-Production%20Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

> **Live Production Edge-AI App (\$0/mo on Cloudflare Workers):** **[https://vision-inspect-ai.haz1624.workers.dev/](https://vision-inspect-ai.haz1624.workers.dev/)**  
> Runs your real quantized **`YOLO26s INT8` (9.51 MB)** ONNX model directly in-browser via **ONNX Runtime Web (WASM)** — open **Camera** (Capture & Inspect or Live Scan), click **Run 30-board batch**, or upload any PCB photo to test live QA inspection, Light/Dark mode, Pareto defect analytics, and CSV audit export.

**VisionInspect AI** is a full-lifecycle computer vision, systems optimization, and MLOps platform built for **automated industrial PCB quality inspection**. It demonstrates end-to-end AI engineering across **Model Development**, **Hardware-Aware Optimization & Dual Deployment (Cloudflare Edge + Docker/FastAPI)**, and **Engineering Project Management**.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Dev["1. Data & Model Development"]
        DATA["5,209 Real PCB Photos<br/>(14,101 Defects · 9 Classes)"] --> TRAIN["PyTorch / YOLO26s Trainer<br/>(RTX 3050 Ti · AMP FP16)"]
        TRAIN --> MLFLOW["MLflow SQLite Tracking<br/>(Metrics, Params, Weights)"]
        TRAIN --> PT["best.pt (19.4 MB)"]
    end

    subgraph Opt["2. Systems Optimization"]
        PT --> EXPORT["ONNX Exporter (Opset 17)<br/>+ Dynamic INT8 Quantization"]
        EXPORT --> FP32["best_fp32.onnx (36.4 MB)"]
        EXPORT --> INT8["best_int8.onnx (9.51 MB, -73.9%)"]
        FP32 --> BENCH["Hardware Benchmark Suite<br/>(CUDA vs CPU · p50/p95/FPS)"]
        INT8 --> BENCH
    end

    subgraph Prod["3. Dual Production Deployment"]
        INT8 --> CF["Cloudflare Workers + Static Assets<br/>(ONNX Runtime Web WASM · $0/mo)"]
        INT8 --> API["FastAPI + Docker Container<br/>(Pure ONNX Runtime + Prometheus)"]
        CF --> UI["Industrial QA Analytics Console<br/>(Yield KPIs, Pareto, Batch Sim, CSV)"]
        API --> UI
    end
```

---

## Key Engineering Highlights

- **Real-World Model Development & Iteration:** Trained and systematically compared `YOLO11n` (2.6M) vs. **`YOLO26s` (9.5M)** on **5,209 real PCB photographs (14,101 labeled defects)** across **9 industrial solder & assembly classes** (`insufficient_solder`, `excess_solder`, `solder_bridge`, `solder_void`, `missing_component`, `shifted_component`, `burn`, `physical_damage`, `oxidation`), tuned for 4 GB VRAM GPUs (`AMP FP16`, `1.98 GB` peak VRAM) with **MLflow SQLite** experiment tracking.
- **Systems Optimization (Computer Engineering Focus):** Verified ONNX graph export (`opset 17`), **Dynamic INT8 quantization (-73.9% model size: `36.4 MB -> 9.51 MB`)** preserving <= 0.02 confidence fidelity on unseen boards, plus automated p50/p95/p99 latency and throughput benchmarking across PyTorch CUDA, PyTorch CPU, ONNX FP32, and ONNX INT8.
- **Dual Production Deployment (Edge + Server):**
  - **Cloudflare Workers Edge-AI (`cloudflare-app/`):** Serves `yolo26s_int8.onnx` (9.51 MB) and metadata APIs (`/api/health`, `/api/model/info`, `/api/real-samples`) from Cloudflare's global edge with structured logging & tracing enabled, executing real YOLO26s inference in-browser via **ONNX Runtime Web (WASM)** at **\$0/month**.
  - **Containerized FastAPI Backend (`src/vision_inspect/`):** Zero-PyTorch `onnxruntime` + NumPy + OpenCV inference server (`Dockerfile`, `docker-compose.yml`), aspect-ratio-preserving letterbox preprocessing, vectorized class-aware NMS, deterministic QA PASS/FAIL gating, and Prometheus `/metrics`.
- **Industrial QA Analytics Console:** Responsive mobile & desktop SaaS dashboard with **Light & Dark mode**, **Live Camera Inspection** (**Capture & Inspect**, throttled **Live Scan** overlay, and front/rear camera switching), real-time **First-Pass Yield KPIs**, **Defect Pareto Breakdown Chart**, **30 bright unseen real PCB test photos** (22 defective across 6 defect classes + 8 clean PASS boards) with **One-Click 30-Board Batch Simulation**, **Pipeline Latency Breakdown Bar** (`Preprocess | Inference | NMS`), **Inspection Audit History with CSV Export**, **View Raw / Annotated Toggle**, and **Live Debounced Confidence & NMS IoU Sliders**.
- **CI/CD & Project Management Governance ([`docs/`](docs/)):**
  - Automated GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): `ruff` linting, 11-test `pytest` suite, and Docker image build validation.
  - Complete engineering lifecycle documentation:
    - [Project Charter, KPIs & Risk Register](docs/PROJECT_CHARTER.md)
    - [System Architecture & Latency Budget](docs/ARCHITECTURE.md)
    - [4-Sprint Agile Roadmap & WBS](docs/SPRINT_ROADMAP.md)
    - [Model Card & Evaluation Report](docs/MODEL_CARD.md)
    - [Deployment Runbook & UAT Checklist](docs/DEPLOYMENT_AND_UAT.md)

---

## Verified Model Iteration & Hardware Benchmarks (5,209 Real PCBs · RTX 3050 Ti)

Evaluated on **687 unseen real validation boards (734 labeled defects)** from [`ParsaVictor/pcb-solder-defect-detection`](https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection):

### Model Progression (`v2.0` → `v3.0` → `v4.0` → `v5.0 Production`)
| Release | Model | Dataset | Peak VRAM | Precision | Recall | **mAP@50** | mAP@50-95 | CUDA FPS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `v2.0` | `YOLO11n` (2.6M) | 189 real PCBs | 1.55 GB | 79.1% | 48.4% | 50.2% | 38.0% | 92.0 FPS |
| `v3.0` | `YOLO11n` (2.6M) | 5,209 real PCBs | 1.58 GB | 68.2% | 71.0% | 71.1% | 43.3% | 80.0 FPS |
| `v4.0` | `YOLO26s` (9.5M) | 5,209 real PCBs (raw) | 1.98 GB | 74.8% | 78.5% | 81.2% | 48.2% | 79.6 FPS |
| **`v5.0`** | **`YOLO26s` (9.5M)** | **3-dataset clean + balanced (`4,957` train)** | **1.96 GB** | **91.4%** | **85.9%** | **92.3% (+11.1%)** | **58.9%** | **79.6 FPS** (`13.3 ms` p95) |

**`YOLO26s v5.0` Per-Class Validation Highlights (687-board benchmark):**
- `shifted_component`: **99.7% mAP@50** (100% Precision, 96.5% Recall)
- `insufficient_solder`: **97.3% mAP@50** (96.8% Recall)
- `solder_void`: **97.2% mAP@50** *(+28.6% over `v4.0`!)*
- `physical_damage`: **96.9% mAP@50** *(+23.1% over `v4.0`!)*
- `missing_component`: **95.0% mAP@50** (100% Precision)
- `solder_bridge`: **91.1% mAP@50** (93.9% Precision)
- `excess_solder`: **90.0% mAP@50** (97.0% Precision)
- `burn`: **70.8% mAP@50** *(+22.2% over `v4.0`!)*

### `YOLO26s` Runtime & Quantization Benchmark (`640×640`, 40 Iterations)
| Runtime | Model | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|---:|---:|
| PyTorch Ultralytics (CUDA) | `best.pt` | 19.38 | 12.57 | 12.53 | 13.26 | **79.56** |
| ONNX Runtime (CPU, FP32) | `best_fp32.onnx` | 36.40 | 60.29 | 61.44 | 66.08 | **16.59** (+29.8% vs PyTorch CPU) |
| PyTorch Ultralytics (CPU) | `best.pt` | 19.38 | 78.23 | 79.25 | 84.97 | **12.78** |
| ONNX Runtime (CPU, INT8) | `best_int8.onnx` | **9.51** (-73.9%) | 96.77 | 97.26 | 105.97 | **10.33** *(Cloudflare Edge artifact)* |

---

## Quickstart

### 1. Environment Setup (Python 3.12+)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch with CUDA support (for NVIDIA GPUs), then project dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[train,gpu,dev]"
```
*(For CPU-only serving/testing, run `pip install -e ".[dev]"`.)*

### 2. Train `v5.0` on Google Colab or Kaggle (Free GPU — One Click)
- **Google Colab (T4 GPU):** Open **[`notebooks/train_yolo26s_colab.ipynb`](https://colab.research.google.com/github/Haz1624/pcb-defect-detection/blob/main/notebooks/train_yolo26s_colab.ipynb)** (`Runtime -> Change runtime type -> T4 GPU`) and click **Run all**.
- **Kaggle Notebooks (Free 30 hrs/wk GPU T4 ×2):** Import **[`notebooks/train_yolo26s_kaggle.ipynb`](notebooks/train_yolo26s_kaggle.ipynb)**, enable **Accelerator: GPU T4 x2** and **Internet: On**, and click **Run All** (or **Save & Run All**).
- Automatically mounts **Google Drive** for disconnect-safe checkpoint auto-resume.
- Downloads, cleans (strips ~1,197 dark fixture frames), and merges **3 verified public PCB datasets** (`ParsaVictor` 5,209 + `keremberke` 189 + `KeenForgeAI/PCB_AoI_KubeEdge-corrected` 1,115 + optional custom Drive photos) via `vision_inspect.data.prepare_v5_colab_dataset`.
- Trains **`YOLO26s`** for 80 epochs with camera-ready augmentations and exports verified **`yolo26s_int8.onnx` (< 25 MB)** directly to Google Drive.

### 3. Local Reproducible Training, Export & Benchmark Pipeline
```powershell
# 1. Download & prepare the 5,209-image real PCB dataset from Hugging Face
python -m vision_inspect.data.prepare_large_solder_dataset

# 2. Train YOLO26s on CUDA GPU with MLflow SQLite tracking (4 GB VRAM safe)
python -m vision_inspect.training.train --model yolo26s.pt --data data/pcb_solder_large/final_solder/data.yaml --epochs 30 --batch 6

# 3. Export verified ONNX FP32 & Dynamic INT8 models
python -m vision_inspect.optimization.export_onnx

# 4. Run hardware benchmark suite (PyTorch vs ONNX Runtime)
python -m vision_inspect.optimization.benchmark --iterations 40
```
*(An offline synthetic PCB dataset generator is also included via `python -m vision_inspect.data.generate_pcb_dataset` and `.\scripts\run_pipeline.ps1`.)*

### 4. Deploy Serverless Edge-AI App to Cloudflare Workers (`$0/mo`)
```powershell
# Copy quantized ONNX model into Cloudflare static assets and deploy
Copy-Item artifacts\models\best_int8.onnx cloudflare-app\public\models\yolo26s_int8.onnx -Force
cd cloudflare-app
npm install
cf deploy
```

### 5. Run Local FastAPI Server, Docker Stack, or Tests
```powershell
# Local FastAPI inference server + QA Dashboard (http://127.0.0.1:8000)
uvicorn vision_inspect.api.main:app --host 127.0.0.1 --port 8000

# Containerized API + Prometheus stack
docker compose up --build -d

# Lint & automated test suite
ruff check src tests
pytest -v
```

---

## Project Structure

```
pcb-defect-detection/
├── artifacts/
│   ├── models/               # Deployed YOLO26s INT8 ONNX (9.51 MB) & training/export reports
│   └── samples/              # 30 unseen real held-out PCB test photographs (22 FAIL + 8 PASS)
├── cloudflare-app/           # Cloudflare Workers + ONNX Runtime Web (WASM) Edge-AI app
│   ├── cloudflare.config.ts  # Workers config (Static Assets + Observability Logs & Traces)
│   ├── src/index.ts          # Edge JSON API (/api/health, /api/model/info, /api/real-samples)
│   ├── index.html            # Live Industrial QA Analytics Console (WASM YOLO26s inference)
│   └── public/               # Static edge assets (models & test samples)
├── configs/                  # Training & serving YAML configurations
├── docs/                     # Project Charter, Architecture, Sprint Roadmap, Model Card, UAT
├── monitoring/               # Prometheus scrape configuration
├── notebooks/                # One-click Google Colab GPU training & INT8 export notebook
├── scripts/                  # One-command pipeline automation scripts
├── src/vision_inspect/
│   ├── data/                 # Real HF dataset loaders (5k & 189) + synthetic PCB generator
│   ├── training/             # PyTorch / Ultralytics YOLO trainer + MLflow SQLite tracking
│   ├── optimization/         # Verified ONNX FP32/INT8 exporter + hardware benchmark suite
│   ├── inference/            # Pure ONNX Runtime engine (letterbox, NMS, QA gate) + visualizer
│   └── api/                  # FastAPI server, Prometheus metrics, and QA Web Dashboard
├── tests/                    # Unit & FastAPI integration test suite (11 pytest tests)
├── Dockerfile                # Lean zero-PyTorch ONNX production container
├── docker-compose.yml        # FastAPI + Prometheus observability stack
└── .github/workflows/ci.yml  # Automated CI (ruff, pytest, Docker build validation)
```
