# VisionInspect AI — End-to-End Industrial PCB Defect Detection & MLOps Platform

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Edge-F38020?logo=cloudflare&logoColor=white)](https://vision-inspect-ai.haz1624.workers.dev/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)](src/vision_inspect/api/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%7C%20CPU%20%7C%20WASM-005CED)](src/vision_inspect/inference/engine.py)
[![Docker](https://img.shields.io/badge/Docker-Production%20Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

**Live Production Edge-AI App (Cloudflare Workers + ONNX Runtime Web):** https://vision-inspect-ai.haz1624.workers.dev/ (`$0/mo` serverless edge inference — runs real `best_fp32.onnx` in-browser via WebAssembly SIMD)

**VisionInspect AI** is a production-grade computer vision and MLOps platform built for **automated industrial PCB quality inspection**. It covers the complete AI engineering lifecycle—from dataset generation and GPU-accelerated model training with MLflow, to ONNX/INT8 systems optimization, hardware benchmarking, containerized FastAPI deployment, Prometheus observability, and formal project management documentation.

---

## Architecture Overview

```
Dataset Generator (YOLO) ─▶ PyTorch/YOLO11n Trainer (CUDA + MLflow)
                                      │
                                      ▼
                    ONNX FP32 Export + Dynamic INT8 Quantization
                                      │
                                      ▼
              Hardware Benchmark Suite (PyTorch vs ONNX CUDA/CPU)
                                      │
                                      ▼
        Pure ONNX Runtime FastAPI Service + QA Web Console + Prometheus
```

### Key Engineering Highlights
- **Model Development & Tracking:** Trains a lightweight YOLO11n defect detector across **6 industrial PCB defect classes** (`missing_hole`, `mouse_bite`, `open_circuit`, `short_circuit`, `spurious_copper`, `missing_component`), tuned for 4 GB+ VRAM GPUs (AMP FP16) with automated **MLflow** experiment logging. Compatible with real public YOLO datasets (e.g., PKU-Market-PCB / Roboflow).
- **Systems Optimization (Computer Engineering Focus):** Exports verified ONNX graphs (`opset 17`), applies **Dynamic INT8 quantization**, and benchmarks PyTorch vs. ONNX Runtime (CUDA & CPU) for **p50/p95/p99 latency, FPS, and model footprint**.
- **Lean Production Deployment:** Pure `onnxruntime` + `numpy` + `OpenCV` inference engine (zero PyTorch runtime dependency), aspect-ratio-preserving letterbox preprocessing, vectorized NumPy NMS, startup warmup, QA PASS/FAIL gating, and interactive Web QA Console.
- **Observability & DevOps:** Prometheus `/metrics` (request counts, defect counts by class, inference latency histograms, RSS memory), multi-stage `Dockerfile`, `docker-compose.yml`, `pytest` suite, and GitHub Actions CI.
- **Project Management Governance:** Full engineering lifecycle docs in [`docs/`](docs/):
  - [Project Charter & Risk Register](docs/PROJECT_CHARTER.md)
  - [System Architecture & Latency Budget](docs/ARCHITECTURE.md)
  - [Agile Sprint Roadmap & WBS](docs/SPRINT_ROADMAP.md)
  - [Model Card & Evaluation Report](docs/MODEL_CARD.md)
  - [Deployment Runbook & UAT Checklist](docs/DEPLOYMENT_AND_UAT.md)

---

## Verified Benchmark Results (5,209-Image Real PCB Solder Dataset · RTX 3050 Ti / 16-Core Intel CPU)

Trained `yolo11n` on the real-world **Hugging Face PCB Solder & Assembly Defect Dataset** (`ParsaVictor/pcb-solder-defect-detection` — **5,209 real PCB photos, 14,101 labeled defects** across 9 industrial classes) for 30 epochs (`batch=8`, AMP FP16, `1.58 GB` peak VRAM, logged in MLflow SQLite), achieving **71.1% overall mAP@50** and **71.0% Recall** across **687 unseen validation boards**:
- **`insufficient_solder`:** **97.4% mAP@50** (98.9% Recall, 86.1% Precision)
- **`missing_component`:** **91.5% mAP@50** (86.5% Recall, 81.3% Precision)
- **`solder_bridge`:** **87.9% mAP@50** (84.5% Recall, 85.8% Precision)
- **`excess_solder`:** **83.7% mAP@50** (80.2% Recall, 77.6% Precision)
- **`shifted_component`:** **82.8% mAP@50** (87.1% Recall, 82.4% Precision)

| Runtime | Model | Size (MB) | Mean (ms) | p95 (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|---:|
| PyTorch Ultralytics (CUDA) | `best.pt` | 5.25 | 12.50 | 17.31 | **80.03** |
| ONNX Runtime (CPU, FP32) | `best_fp32.onnx` | 10.18 | 30.78 | 34.08 | **32.49** (+34.5% vs PyTorch CPU) |
| PyTorch Ultralytics (CPU) | `best.pt` | 5.25 | 41.40 | 45.64 | **24.16** |
| ONNX Runtime (CPU, INT8) | `best_int8.onnx` | **2.89** (-71.6%) | 59.04 | 67.68 | **16.94** |

*(Also includes `prepare_large_solder_dataset.py`, `prepare_real_pcb_dataset.py`, and `generate_pcb_dataset.py` for reproducible dataset preparation.)*

---

## Quickstart

### 1. Environment Setup (Windows PowerShell with Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch with CUDA support (for NVIDIA GPUs), then project dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[train,gpu,dev]"
```
*(For CPU-only environments, simply run `pip install -e ".[train,dev]"`.)*

### 2. Run the Full End-to-End MLOps Pipeline
Run all 4 stages in one command:
```powershell
.\scripts\run_pipeline.ps1 -Epochs 15 -Batch 8
```
Or run each stage individually:
```powershell
# 1. Generate YOLO PCB defect dataset (or pass your own --data path/to/data.yaml)
python -m vision_inspect.data.generate_pcb_dataset

# 2. Train YOLO11n on CUDA GPU with MLflow tracking
python -m vision_inspect.training.train --epochs 15 --batch 8

# 3. Export verified ONNX FP32 & Dynamic INT8 models
python -m vision_inspect.optimization.export_onnx

# 4. Run hardware benchmark suite (PyTorch vs ONNX CUDA & CPU)
python -m vision_inspect.optimization.benchmark
```

### 3. Launch the Production Inference API & QA Web Dashboard
```powershell
uvicorn vision_inspect.api.main:app --host 127.0.0.1 --port 8000
```
Open:
- **Interactive QA Dashboard:** http://127.0.0.1:8000/
- **OpenAPI Swagger Docs:** http://127.0.0.1:8000/docs
- **Prometheus Metrics:** http://127.0.0.1:8000/metrics

### 4. Run Tests & Linting
```powershell
ruff check src tests
pytest -v
```

### 5. Deploy with Docker + Prometheus
```bash
docker compose up --build -d
```

---

## Project Structure

```
vision-inspect-ai/
├── configs/                  # Training & serving YAML configurations
├── docs/                     # Project Charter, Architecture, Sprint Roadmap, Model Card, UAT
├── monitoring/               # Prometheus scrape configuration
├── scripts/                  # One-command pipeline automation scripts
├── src/vision_inspect/
│   ├── data/                 # Procedural PCB defect dataset generator (YOLO format)
│   ├── training/             # PyTorch/YOLO11n trainer + MLflow experiment tracking
│   ├── optimization/         # ONNX FP32/INT8 exporter + hardware benchmark suite
│   ├── inference/            # Pure ONNX Runtime engine (letterbox, NMS, QA gate) + visualizer
│   └── api/                  # FastAPI server, Prometheus metrics, and QA Web Dashboard
├── tests/                    # Unit & API integration test suite (pytest)
├── Dockerfile                # Lean ONNX-only production container
├── docker-compose.yml        # API + Prometheus observability stack
└── .github/workflows/ci.yml  # Automated CI pipeline (ruff, pytest, Docker build)
```

---

## Using Real Public Industrial Datasets
To train on a real-world dataset (such as **PKU-Market-PCB** or any Roboflow YOLO export), pass your dataset's `data.yaml`:
```powershell
python -m vision_inspect.training.train --data path/to/your_dataset/data.yaml --epochs 30 --batch 8
```
