# Project Charter — VisionInspect AI

| Field | Detail |
|---|---|
| **Project Name** | VisionInspect AI — Automated PCB Defect Inspection System |
| **Project Lead** | AI Systems Engineer (Computer Engineering) |
| **Target Domain** | Electronics Manufacturing Quality Assurance (SMT / PCB Line) |
| **Version** | 1.0.0 |
| **Status** | Production-Ready Prototype |

---

## 1. Business Problem & Objective
Manual optical inspection of Printed Circuit Boards (PCBs) suffers from operator fatigue, inconsistent defect classification, and throughput bottlenecks on high-speed SMT lines. **VisionInspect AI** automates defect detection across 6 critical manufacturing defect classes (`missing_hole`, `mouse_bite`, `open_circuit`, `short_circuit`, `spurious_copper`, `missing_component`), providing real-time PASS/FAIL gating, annotated audit overlays, and full operational observability.

## 2. Project Scope

### In Scope
- Reproducible YOLO-format PCB dataset generator and compatibility with real-world industrial datasets (e.g., PKU-Market-PCB / Roboflow exports).
- PyTorch / Ultralytics YOLO training pipeline with MLflow experiment tracking.
- Model optimization pipeline: ONNX FP32 export, graph verification, Dynamic INT8 quantization, and automated CUDA vs. CPU latency/throughput benchmarking.
- Containerized FastAPI inference service (zero PyTorch runtime dependency) with QA policy gating, interactive web console, and Prometheus metrics.
- CI/CD automated linting, testing, and Docker build validation.

### Out of Scope (Phase 2 Backlog)
- Direct PLC / conveyor actuator hardware signaling (Modbus/OPC-UA).
- Multi-camera synchronized stereo rig calibration.
- Automated active-learning human-in-the-loop relabeling portal.

---

## 3. Success KPIs & Service Level Agreements (SLAs)

| Category | Metric | Target SLA | Verification Method |
|---|---|---|---|
| **Model Quality** | Validation mAP@50 | >= 0.85 | Ultralytics validation + MLflow report |
| **Critical Defect Recall** | Recall on `open_circuit`, `short_circuit`, `missing_component` | >= 0.90 | Per-class confusion matrix |
| **Inference Latency** | p95 model inference time (640x640, CUDA) | <= 25 ms | `benchmark.py` (50 iterations) |
| **Edge/CPU Fallback** | p95 model inference time (640x640, ONNX CPU) | <= 120 ms | `benchmark.py` (50 iterations) |
| **Container Footprint** | Runtime container free of PyTorch bloat | ONNX Runtime only | `Dockerfile` multi-stage build |
| **Reliability** | Automated test pass rate & readiness health checks | 100% CI pass | GitHub Actions (`ci.yml`) |

---

## 4. Hardware Constraints & Target Environments
- **Development / Training Node:** Workstation/Laptop with NVIDIA RTX 3050 Ti (4 GB VRAM) — requires memory-conscious batching (`batch=8`, AMP FP16, Nano architecture).
- **Production Serving Targets:** Edge industrial PCs (NVIDIA Jetson Orin / x86 IPC) or cloud container runtimes (AWS ECS / GCP Cloud Run).

---

## 5. Risk Register & Mitigations

| ID | Risk | Likelihood | Impact | Mitigation Strategy |
|---|---|---|---|---|
| R-01 | GPU Out-of-Memory (OOM) during training on 4 GB VRAM | Medium | High | Use lightweight `yolo11n`, `batch=8`, mixed precision (AMP), and configurable YAML parameters. |
| R-02 | Accuracy degradation after INT8 quantization | Medium | Medium | Benchmark FP32 vs. INT8 side-by-side; keep FP32 ONNX as default for GPU and INT8 for CPU-constrained edge nodes. |
| R-03 | Lighting / solder-mask color drift on factory floor | High | High | Include multi-palette solder mask augmentation, illumination gradients, and sensor noise in training data; monitor confidence drift via Prometheus. |
| R-04 | Cold-start latency spike on first production request | Medium | Low | Execute configurable `warmup_runs` during FastAPI lifespan startup before `/ready` returns `200 OK`. |
