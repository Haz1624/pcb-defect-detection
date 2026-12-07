# System Architecture — VisionInspect AI (`v5.0`)

## 1. End-to-End MLOps & Dual Production Architecture

```mermaid
flowchart LR
    subgraph Dev["1. Data-Centric Development & Promotion Gate"]
        DATA["3-Dataset Clean PCB Corpus<br/>(4,957 Train · 9 Classes · Dark-Filtered)"] --> TRAIN["PyTorch / YOLO26s v5.0 Trainer<br/>(RTX 3050 Ti / Colab / Kaggle · AMP FP16)"]
        TRAIN --> GATE["MLflow SQLite + Promotion Gate<br/>(v5.0 92.3% Promoted · v6.0 800px Audited)"]
        TRAIN --> PT["best.pt (19.4 MB)"]
    end

    subgraph Opt["2. Systems Optimization"]
        PT --> EXPORT["ONNX Exporter (Opset 17 + onnxslim)<br/>+ Dynamic QUInt8 Quantization"]
        EXPORT --> FP32["best_fp32.onnx (36.4 MB)"]
        EXPORT --> INT8["best_int8.onnx (9.51 MB, -73.9%)"]
        FP32 --> BENCH["Hardware Benchmark Suite<br/>(CUDA vs CPU vs Browser WASM)"]
        INT8 --> BENCH
    end

    subgraph Prod["3. Dual Production Deployment"]
        INT8 --> CF["Cloudflare Workers + Static Assets<br/>(Offline PWA · Latency-Gated WebGPU->WASM · $0/mo)"]
        INT8 --> ENGINE["Pure ONNX Runtime Engine<br/>(Letterbox + NumPy NMS + QA Gate)"]
        ENGINE --> API["FastAPI + Docker Container<br/>(/predict, /batch-predict, /health, /metrics)"]
        CF --> UI["Responsive Mobile & Desktop QA Console<br/>(Live Camera, 30-Board Batch, Dark Mode, CSV)"]
        API --> UI
        API --> PROM["Prometheus Observability<br/>(Latency Histograms, Defect Counters, RSS)"]
    end
```

---

## 2. Key Computer Systems Design Decisions

1. **Dual Deployment (Zero-Cost Global Edge PWA + Containerized Server):**
   - **Cloudflare Workers Edge-AI PWA (`cloudflare-app/`):** Serves `yolo26s_int8.onnx` (`9.51 MB`, well under Cloudflare's 25 MB static asset limit), 30 visually verified held-out PCB samples, PWA assets (`manifest.webmanifest`, `sw.js`, icons), and Edge JSON APIs (`/api/health`, `/api/model/info`, `/api/real-samples`) with Workers logs & tracing enabled. Inference runs 100% locally in the user's browser — zero image upload latency, full privacy, and $0/month hosting.
   - **Containerized FastAPI Server (`src/vision_inspect/` + `Dockerfile`):** Installs **only** `onnxruntime`, `opencv-python-headless`, `numpy`, and `fastapi` (zero PyTorch/CUDA training bloat) for factory LAN or GPU server deployments with Prometheus scraping.
2. **Latency-Gated WebGPU → WASM Browser Execution:**
   - Loads `ort.webgpu.min.js` and runs a real startup warmup benchmark before selecting the execution provider.
   - If WebGPU executes cleanly in `< 350 ms` with finite outputs, the console runs on `ONNX WebGPU`; otherwise (e.g., when ORT Web `1.20.1` bounces Dynamic INT8 ops between GPU and CPU memory, observed at ~8,075 ms), it automatically routes to fast **`ONNX WASM` (~528 ms — 15× faster)**.
3. **Offline-Capable Installable PWA (`sw.js` + `manifest.webmanifest`):**
   - Uses a cache-first strategy for immutable heavy assets (`/models/yolo26s_int8.onnx`, `/samples/*.jpg`, icons, and ORT runtime bundles) and network-first with cache fallback for the HTML shell and Edge APIs, enabling home-screen installation and offline inspection.
4. **Serialized Live Camera & Capture Pipeline:**
   - Supports rear camera (`facingMode: "environment"`), front/rear flip, **Capture & Inspect** (single crisp frame logged to Audit History & KPIs), and throttled **Live Scan (~2 FPS)** drawing pixel-aligned bounding boxes onto a transparent overlay canvas matching the `<video>` `object-fit: contain` geometry.
   - Enforces a promise mutex (`inFlightInference`) so `ortSession.run()` is never invoked concurrently across live scan, sliders, and capture actions, and automatically releases all `MediaStreamTrack`s on close, view switch, or `pagehide`.
5. **Aspect-Ratio-Preserving Letterbox & Deterministic QA Policy:**
   - Both the Python engine (`engine.py`) and browser engine (`cloudflare-app/index.html`) apply identical `640×640` symmetric `114`-gray letterbox preprocessing, vectorized class-aware NMS, exact inverse coordinate remapping, and deterministic QA gating (`max_allowed_defects`, `critical_classes`).
6. **Responsive Multi-Viewport UI (`1920px` → `360px`):**
   - **Wide (`>= 1600px`):** Fluid `1800px` max-width, `1fr / 420px` split with `position: sticky` QA report panel.
   - **Laptop (`1366×768`):** Compact KPIs + `calc(100vh - ...)` viewport keeping Confidence & NMS IoU sliders visible above the fold without scrolling.
   - **Phone (`< 640px`):** Fixed bottom tab bar + sticky bottom action bar respecting `env(safe-area-inset-bottom)`, primary rear Camera CTA, collapsible Settings bottom sheet, stacked anomaly/audit cards, and `>= 44×44px` tap targets.

---

## 3. Inference Latency Budgets

### A. Server / Edge GPU Path (FastAPI + ONNX CUDA — Target: `< 50 ms`)
| Stage | Budget | Implementation |
|---|---:|---|
| HTTP upload + JPEG decode | <= 6 ms | `cv2.imdecode` on raw byte buffer |
| Letterbox + RGB/NCHW normalize | <= 4 ms | Contiguous `float32` NumPy array |
| Model forward pass (`YOLO26s` CUDA) | <= 15 ms | `CUDAExecutionProvider` (`13.3 ms` p95) |
| Vectorized NMS + QA policy check | <= 3 ms | Class-aware NumPy IoU suppression |
| JSON serialization (optional overlay) | <= 8 ms | Pydantic v2 + JPEG quality 92 |
| **Total End-to-End** | **<= 36 ms** | **~27+ FPS single-stream sustained** |

### B. Zero-Server Browser PWA Path (Cloudflare Workers + ONNX Runtime Web WASM)
| Stage | Observed (`real_pcb_02.jpg`) | Implementation |
|---|---:|---|
| Offscreen canvas letterbox + CHW `Float32Array` | ~12.5 ms | HTML5 Canvas 2D |
| `YOLO26s v5.0 INT8` (`9.51 MB`) forward pass | ~527.9 ms | ONNX Runtime Web (`wasm` SIMD) |
| Class-aware NMS + canvas overlay render | ~12.1 ms | Typed-array postprocessing + collision-free labels |
| **Total Browser Pipeline** | **~552.5 ms** | **~1.8–2.0 FPS live camera & instant single-board QA** |
