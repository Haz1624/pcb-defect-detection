# Agile Sprint Roadmap & Work Breakdown Structure (WBS)

## Delivery Methodology
Executed in **4 one-week Agile sprints** using feature branches, automated CI checks, and milestone acceptance gates.

---

## Sprint Plan & Milestones

| Sprint | Focus Area | Key Deliverables | Definition of Done (DoD) | Status |
|---|---|---|---|---|
| **Sprint 1** | Requirements, Architecture & Data Pipeline | Project Charter, Architecture Spec, YAML config system, reproducible YOLO PCB dataset generator (6 classes + 10% clean PASS boards) | Unit tests pass; dataset summary & YOLO labels verified | Completed |
| **Sprint 2** | Model Development & Experiment Tracking | PyTorch/YOLO11n CUDA training pipeline (`configs/training.yaml`), MLflow logging of params/metrics/weights, validation report | Model trains reproducibly on 4 GB VRAM GPU; `best.pt` and `training_report.json` generated | Completed |
| **Sprint 3** | Model Optimization & Systems Benchmarking | Verified ONNX FP32 exporter, Dynamic INT8 quantization, automated PyTorch vs. ONNX (CUDA/CPU) latency & FPS benchmark suite | ONNX graph passes `onnx.checker`; Markdown & JSON benchmark reports generated | Completed |
| **Sprint 4** | Production Serving, DevOps & UAT Handover | Pure ONNX FastAPI service, QA Dashboard UI, Prometheus metrics, Docker Compose stack, GitHub Actions CI, UAT Runbook & Model Card | `ruff` clean, 100% `pytest` pass, live API/UI verified end-to-end | Completed |

---

## Work Breakdown Structure (WBS)
1. **1.0 Initiation & Governance**
   - 1.1 Define KPIs, SLAs, and Risk Register (`PROJECT_CHARTER.md`)
   - 1.2 Hardware sizing & architecture specification (`ARCHITECTURE.md`)
2. **2.0 Data & Model Development**
   - 2.1 Synthetic/Industrial YOLO dataset pipeline (`generate_pcb_dataset.py`)
   - 2.2 CUDA-tuned training & MLflow tracking (`train.py`)
3. **3.0 Optimization & Hardware Profiling**
   - 3.1 ONNX FP32 export & INT8 quantization (`export_onnx.py`)
   - 3.2 Multi-runtime latency/throughput benchmarking (`benchmark.py`)
4. **4.0 Production Deployment & Operations**
   - 4.1 Pure ONNX Runtime inference engine & visualizer (`engine.py`, `visualizer.py`)
   - 4.2 FastAPI REST API, QA Dashboard & Prometheus `/metrics` (`api/`)
   - 4.3 Containerization (`Dockerfile`, `docker-compose.yml`) & CI/CD (`.github/workflows/ci.yml`)
   - 4.4 UAT verification & operational handover (`DEPLOYMENT_AND_UAT.md`)
