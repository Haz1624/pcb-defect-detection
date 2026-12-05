# Deployment Runbook & User Acceptance Testing (UAT)

## 1. Deployment Options

### Option A: Local Production Server (Windows / Linux)
```bash
# 1. Start the FastAPI inference server
uvicorn vision_inspect.api.main:app --host 0.0.0.0 --port 8000
```
Access:
- **QA Web Dashboard:** `http://localhost:8000/`
- **Interactive OpenAPI Docs:** `http://localhost:8000/docs`
- **Prometheus Metrics:** `http://localhost:8000/metrics`

### Option B: Containerized Stack (Docker + Prometheus)
```bash
docker compose up --build -d
```
- Inference API: `http://localhost:8000`
- Prometheus UI: `http://localhost:9090`

---

## 2. User Acceptance Testing (UAT) Checklist

| Test ID | Verification Scenario | Expected Outcome | Pass/Fail |
|---|---|---|---|
| UAT-01 | `GET /health` and `GET /ready` | HTTP 200, `ready: true`, expected `active_providers` reported | [ ] |
| UAT-02 | `POST /predict` with clean PASS PCB image | HTTP 200, `qa_status: "PASS"`, `defect_count: 0` | [ ] |
| UAT-03 | `POST /predict` with defective PCB image | HTTP 200, `qa_status: "FAIL"`, bounding boxes & classes returned | [ ] |
| UAT-04 | `POST /predict/annotated` | Returns JPEG image with color-coded boxes + `X-QA-Status` header | [ ] |
| UAT-05 | `POST /predict` with corrupt/non-image file | HTTP 400 clean error response (no unhandled 500 crash) | [ ] |
| UAT-06 | `POST /batch-predict` with 4 images | HTTP 200, accurate `passed`/`failed` totals within latency SLA | [ ] |
| UAT-07 | `GET /metrics` | Exposes `vision_inspect_requests_total`, latency histograms, and process RSS | [ ] |
| UAT-08 | Web Dashboard (`/`) interactive workflow | Threshold sliders update predictions; annotated feed & anomaly table render cleanly | [ ] |

---

## 3. Rollback Procedure
1. Keep the previous verified ONNX artifact versioned as `artifacts/models/best_fp32_v<prev>.onnx`.
2. Update `VISION_INSPECT_MODEL_PATH` in `.env` or `docker-compose.yml` to point to the previous artifact.
3. Restart the service (`docker compose restart vision-inspect-api`) and verify `GET /ready` returns `200 OK`.
