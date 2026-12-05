# System Architecture — VisionInspect AI

## 1. End-to-End MLOps & Inference Architecture

```mermaid
flowchart LR
    subgraph Dev["1. Model Development & Tracking"]
        DATA["PCB Dataset Pipeline<br/>(Synthetic / PKU-PCB YOLO)"] --> TRAIN["PyTorch / YOLO11n Trainer<br/>(CUDA AMP FP16)"]
        TRAIN --> MLFLOW["MLflow Tracking<br/>(Params, mAP, Artifacts)"]
        TRAIN --> PT["best.pt Weights"]
    end

    subgraph Opt["2. Systems Optimization"]
        PT --> EXPORT["ONNX Exporter<br/>(Opset 17 + Graph Check)"]
        EXPORT --> FP32["best_fp32.onnx"]
        EXPORT --> INT8["best_int8.onnx<br/>(Dynamic QUInt8)"]
        FP32 --> BENCH["Hardware Benchmark Suite<br/>(PyTorch vs ORT CUDA/CPU)"]
        INT8 --> BENCH
    end

    subgraph Prod["3. Production Serving & Observability"]
        FP32 --> ENGINE["Pure ONNX Runtime Engine<br/>(Letterbox + NumPy NMS + QA Gate)"]
        ENGINE --> API["FastAPI Service<br/>(/predict, /batch-predict, /health)"]
        API --> UI["QA Inspection Dashboard<br/>(Live Web Console)"]
        API --> PROM["Prometheus Metrics<br/>(/metrics: Latency, Defects, RSS)"]
    end
```

---

## 2. Key Computer Systems Design Decisions

1. **Decoupled Training vs. Serving Runtime:**
   - Training uses PyTorch + Ultralytics + MLflow (`requirements.txt`).
   - Production serving (`Dockerfile`) installs **only** `onnxruntime`, `opencv-python-headless`, `numpy`, and `fastapi`—eliminating gigabytes of PyTorch/CUDA training bloat and reducing attack surface.
2. **Aspect-Ratio-Preserving Letterbox Preprocessing:**
   - Resizes arbitrary inspection camera resolutions to `640x640` with symmetric padding (`114` gray border) and exact inverse coordinate remapping back to native camera pixels.
3. **Zero-Cold-Start Readiness Gate:**
   - The FastAPI lifespan hook initializes the `onnxruntime.InferenceSession` with `ORT_ENABLE_ALL` graph optimizations and runs `warmup_runs` dummy inferences so JIT kernels and CUDA memory arenas are pre-allocated before traffic arrives.
4. **Hardware-Aware Execution Provider Fallback:**
   - Configured with `device=auto`, the engine prioritizes `CUDAExecutionProvider` on NVIDIA GPUs and seamlessly falls back to `CPUExecutionProvider` on CPU-only edge boxes or CI runners.
5. **Deterministic QA Policy Engine:**
   - Separates raw ML bounding-box detections from business quality-control rules (`max_allowed_defects`, `critical_classes`), allowing factory engineers to tighten QA tolerances via YAML/env vars without retraining the model.

---

## 3. Request Latency Budget (Target: < 50 ms End-to-End on GPU)

| Stage | Budget | Implementation |
|---|---:|---|
| HTTP upload + JPEG decode | <= 6 ms | `cv2.imdecode` on raw byte buffer |
| Letterbox + RGB/NCHW normalize | <= 4 ms | Contiguous `float32` NumPy array |
| Model forward pass (ONNX CUDA) | <= 15 ms | `CUDAExecutionProvider`, `ORT_ENABLE_ALL` |
| Vectorized NMS + QA policy check | <= 3 ms | Class-aware NumPy IoU suppression |
| JSON serialization (optional overlay) | <= 8 ms | Pydantic v2 + JPEG quality 92 |
| **Total End-to-End** | **<= 36 ms** | **~27+ FPS single-stream sustained** |
