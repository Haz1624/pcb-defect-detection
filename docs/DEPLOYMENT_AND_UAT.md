# Deployment Runbook & User Acceptance Testing (UAT) — `v5.0`

## 1. Deployment Options

### Option A: Cloudflare Workers Edge-AI PWA (Primary Live Production — `$0/mo`)
- **Live URL:** `https://vision-inspect-ai.haz1624.workers.dev/`
- **Configuration:** `cloudflare-app/cloudflare.config.ts` (Static Assets + Workers Observability Logs & Traces)

```powershell
# 1. Copy verified quantized v5.0 INT8 ONNX model into Cloudflare static assets
Copy-Item artifacts\models\best_int8.onnx cloudflare-app\public\models\yolo26s_int8.onnx -Force

# 2. Build & deploy to Cloudflare global edge
cd cloudflare-app
npm install
cf deploy
```

Edge Endpoints:
- **Live PWA Dashboard:** `https://vision-inspect-ai.haz1624.workers.dev/`
- **Edge Health API:** `https://vision-inspect-ai.haz1624.workers.dev/api/health`
- **Model Metadata API:** `https://vision-inspect-ai.haz1624.workers.dev/api/model/info`
- **30 Curated Samples API:** `https://vision-inspect-ai.haz1624.workers.dev/api/real-samples`
- **PWA Manifest & Service Worker:** `/manifest.webmanifest`, `/sw.js`

### Option B: Local FastAPI Server (Windows / Linux)
```powershell
# Start the local FastAPI + ONNX Runtime server
uvicorn vision_inspect.api.main:app --host 127.0.0.1 --port 8000
```
Access:
- **QA Web Dashboard:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Prometheus Metrics:** `http://127.0.0.1:8000/metrics`

### Option C: Containerized Stack (Docker + Prometheus)
```powershell
docker compose up --build -d
```
- Inference API: `http://localhost:8000`
- Prometheus UI: `http://localhost:9090`

---

## 2. User Acceptance Testing (UAT) Checklist (`v5.0` Verified)

| Test ID | Verification Scenario | Expected Outcome | Status |
|---|---|---|---|
| UAT-01 | `GET /api/health`, `/api/model/info`, `/api/real-samples` | HTTP `200`, `model_version: "5.0.0-yolo26s-int8"`, `val_map50: 0.923`, `count: 30` | [x] |
| UAT-02 | PWA Manifest, Icons & Service Worker (`/manifest.webmanifest`, `/sw.js`) | HTTP `200`, `display: "standalone"`, `theme_color: "#0f62fe"`, 3 valid PNG icons, offline model caching | [x] |
| UAT-03 | Latency-Gated WebGPU → WASM Init | Selects fast `ONNX WASM` (~528 ms) when WebGPU INT8 fallback exceeds 350 ms; zero console errors | [x] |
| UAT-04 | Empty State, Drag-and-Drop & 30-Board Thumbnail Strip | Dashed dropzone, clickable 30 bright real PCB thumbnails, skeleton KPI/latency placeholders, `Annotated/Raw` disabled with tooltip | [x] |
| UAT-05 | Single Inspection, 30-Board Batch, Toasts & Shortcuts (`U`, `Space`, `A`) | Large colored `PASS` / `FAIL · XX.X%` badge, consistent per-class colors across canvas/anomalies/Pareto, toast notification, CSV export | [x] |
| UAT-06 | Live Camera Inspection (Capture & Inspect + Live Scan) | Opens rear camera, runs ~2 FPS throttled live scan without audit spam, logs 1 clean entry on Capture, releases tracks on Close | [x] |
| UAT-07 | Responsive Layout (`1920×1080`, `1366×768`, `390×844`, `360×800`) | Wide `1800px` + sticky QA; `1366×768` sliders visible above fold (`47.9px` margin); mobile zero horizontal scroll + viewport & PASS/FAIL badge above fold + bottom sheet & stacked cards | [x] |
| UAT-08 | FastAPI Backend & Automated CI (`ruff` + `pytest`) | `POST /predict`, `/predict/annotated`, `/batch-predict`, `/metrics`, corrupt-image `400` handling — `14/14` pytest tests pass | [x] |

---

## 3. Rollback Procedure

### Cloudflare Workers Edge-AI
1. List recent deployed versions: `cf versions list` (or view Deployments in Cloudflare Dashboard).
2. Roll back instantaneously to a previous version ID (e.g., `v4.0` or prior UI build) via `cf rollback <version-id>`, or restore the previous `best_int8.onnx` artifact and run `cf deploy`.
3. Verify `GET /api/health` and `GET /api/model/info` return `200 OK` with the expected `model_version`.

### Docker / FastAPI Server
1. Keep the previous verified ONNX artifact versioned as `artifacts/models/best_int8_v<prev>.onnx`.
2. Update `VISION_INSPECT_MODEL_PATH` in `.env` or `configs/serving.yaml` to point to the previous artifact.
3. Restart the service (`docker compose restart vision-inspect-api`) and verify `GET /ready` returns `200 OK`.
