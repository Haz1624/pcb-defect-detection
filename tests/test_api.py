"""Integration tests for the VisionInspect AI FastAPI service."""

from __future__ import annotations

import cv2
from fastapi.testclient import TestClient

from vision_inspect.api.main import create_app
from vision_inspect.config import ServingSettings
from vision_inspect.data.generate_pcb_dataset import generate_pcb_sample


def _make_client(tmp_path) -> TestClient:
    settings = ServingSettings(model_path=str(tmp_path / "nonexistent.onnx"), device="cpu")
    app = create_app(settings)
    return TestClient(app)


def test_health_ready_and_model_info(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["ready"] is True

        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True

        info = client.get("/model/info")
        assert info.status_code == 200
        assert len(info.json()["classes"]) == 6


def test_predict_and_annotated_endpoints(tmp_path) -> None:
    img, _ = generate_pcb_sample(img_size=640, seed=55)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    img_bytes = buf.tobytes()

    with _make_client(tmp_path) as client:
        res = client.post(
            "/predict?include_annotated=true",
            files={"file": ("board.jpg", img_bytes, "image/jpeg")},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["qa_status"] in {"PASS", "FAIL"}
        assert data["annotated_image_base64"] is not None
        assert data["latency"]["total_ms"] >= 0

        ann = client.post(
            "/predict/annotated",
            files={"file": ("board.jpg", img_bytes, "image/jpeg")},
        )
        assert ann.status_code == 200
        assert ann.headers["content-type"] == "image/jpeg"
        assert "X-QA-Status" in ann.headers


def test_invalid_image_returns_400(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        res = client.post(
            "/predict",
            files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
        )
        assert res.status_code == 400


def test_prometheus_metrics_and_sample_endpoint(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        sample = client.get("/sample-pcb?defect_free=true&seed=12")
        assert sample.status_code == 200
        assert sample.headers["content-type"] == "image/jpeg"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "vision_inspect_process_memory_mb" in metrics.text
