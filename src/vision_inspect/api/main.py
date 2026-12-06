"""FastAPI Production Inference Server for VisionInspect AI."""

from __future__ import annotations

import base64
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
import psutil
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from vision_inspect import __version__
from vision_inspect.api.metrics import (
    DEFECTS_DETECTED,
    END_TO_END_LATENCY_MS,
    INFERENCE_LATENCY_MS,
    PROCESS_MEMORY_MB,
    REQUEST_COUNT,
)
from vision_inspect.api.schemas import (
    BatchPredictionResponse,
    DetectionItem,
    HealthResponse,
    LatencyBreakdown,
    PredictionResponse,
)
from vision_inspect.config import PROJECT_ROOT, ServingSettings, load_serving_settings
from vision_inspect.data.generate_pcb_dataset import generate_pcb_sample
from vision_inspect.inference.engine import InferenceResult, VisionInspectionEngine
from vision_inspect.inference.visualizer import render_annotated_image

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = PROJECT_ROOT / "artifacts" / "samples"


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
    return image


def _encode_jpg_base64(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Failed to encode JPEG image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _build_prediction_response(
    request_id: str,
    image_bgr: np.ndarray,
    result: InferenceResult,
    include_annotated: bool,
    e2e_ms: float,
) -> PredictionResponse:
    annotated_b64: str | None = None
    if include_annotated:
        annotated = render_annotated_image(image_bgr, result)
        annotated_b64 = _encode_jpg_base64(annotated)

    return PredictionResponse(
        request_id=request_id,
        qa_status=result.qa_status,
        defect_count=len(result.detections),
        critical_defects=result.critical_defects,
        detections=[
            DetectionItem(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=round(d.confidence, 4),
                bbox=[round(v, 2) for v in d.bbox],
            )
            for d in result.detections
        ],
        image_size={"width": result.image_width, "height": result.image_height},
        latency=LatencyBreakdown(
            preprocess_ms=result.preprocess_time_ms,
            inference_ms=result.inference_time_ms,
            postprocess_ms=result.postprocess_time_ms,
            total_ms=round(e2e_ms, 2),
        ),
        engine_mode=result.engine_mode,
        annotated_image_base64=annotated_b64,
    )


def create_app(settings: ServingSettings | None = None) -> FastAPI:
    """Application factory supporting custom settings for production and tests."""
    app_settings = settings or load_serving_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.start_time = time.time()
        application.state.settings = app_settings
        application.state.engine = VisionInspectionEngine(app_settings)
        yield

    app = FastAPI(
        title="VisionInspect AI — Industrial Defect Detection API",
        version=__version__,
        description=(
            "Production-ready ONNX Runtime computer vision inspection API with "
            "QA pass/fail gating, annotated overlays, and Prometheus telemetry."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_engine() -> VisionInspectionEngine:
        engine = getattr(app.state, "engine", None)
        if engine is None:
            engine = VisionInspectionEngine(app_settings)
            app.state.engine = engine
        return engine

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> Any:
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return HTMLResponse("<h1>VisionInspect AI API</h1><p>Visit <a href='/docs'>/docs</a></p>")

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        engine = _get_engine()
        meta = engine.metadata()
        proc = psutil.Process()
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
        PROCESS_MEMORY_MB.set(rss_mb)
        start_ts = getattr(app.state, "start_time", time.time())
        return HealthResponse(
            status="ok" if engine.is_ready else "degraded",
            ready=engine.is_ready,
            engine_mode=meta["engine_mode"],
            active_providers=meta["active_providers"],
            model_loaded=meta["model_loaded"],
            model_version=meta["model_version"],
            uptime_sec=round(time.time() - start_ts, 2),
            system={
                "cpu_percent": psutil.cpu_percent(interval=None),
                "process_rss_mb": rss_mb,
            },
        )

    @app.get("/ready", tags=["System"])
    def readiness() -> dict[str, Any]:
        engine = _get_engine()
        if not engine.is_ready:
            raise HTTPException(status_code=503, detail="Inference engine not ready.")
        return {"ready": True, "engine_mode": engine.engine_mode}

    @app.get("/model/info", tags=["System"])
    def model_info() -> dict[str, Any]:
        return _get_engine().metadata()

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        proc = psutil.Process()
        PROCESS_MEMORY_MB.set(proc.memory_info().rss / (1024 * 1024))
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/real-samples", tags=["Demo"])
    def list_real_samples() -> dict[str, Any]:
        """List unseen held-out real SMT/PCB test photographs bundled for live QA demos."""
        if not SAMPLES_DIR.exists():
            return {"count": 0, "samples": []}
        files = sorted(p.name for p in SAMPLES_DIR.glob("real_pcb_*.jpg"))
        return {"count": len(files), "samples": files}

    @app.get("/real-samples/{sample_name}", tags=["Demo"])
    def get_real_sample(sample_name: str) -> Response:
        """Serve one unseen real SMT/PCB test photograph by filename."""
        safe_name = Path(sample_name).name
        if not safe_name.startswith("real_pcb_") or not safe_name.endswith(".jpg"):
            raise HTTPException(status_code=400, detail="Invalid sample filename.")
        target = SAMPLES_DIR / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail="Sample PCB image not found.")
        return Response(content=target.read_bytes(), media_type="image/jpeg")

    @app.get("/sample-pcb", tags=["Demo"])
    def sample_pcb(
        defect_free: bool = Query(default=False, description="Generate a clean PASS board if true"),
        seed: int | None = Query(default=None, description="Optional RNG seed for reproducibility"),
    ) -> Response:
        """Synthesize a realistic sample PCB image (JPEG) for live QA dashboard testing."""
        effective_seed = seed if seed is not None else int(time.time() * 1000) % 1_000_000
        img_bgr, _ = generate_pcb_sample(
            img_size=app_settings.img_size,
            seed=effective_seed,
            defect_free=defect_free,
        )
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to generate sample PCB image.")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    @app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    async def predict(
        file: Annotated[UploadFile, File(description="PCB image file (JPEG/PNG)")],
        conf: Annotated[float | None, Query(ge=0.01, le=0.99)] = None,
        iou: Annotated[float | None, Query(ge=0.05, le=0.95)] = None,
        include_annotated: Annotated[bool, Query()] = False,
    ) -> PredictionResponse:
        t_start = time.perf_counter()
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        image_bgr = _decode_image_bytes(raw_bytes)
        engine = _get_engine()
        result = engine.predict(image_bgr, conf_threshold=conf, iou_threshold=iou)
        e2e_ms = (time.perf_counter() - t_start) * 1000.0

        REQUEST_COUNT.labels(endpoint="/predict", qa_status=result.qa_status).inc()
        INFERENCE_LATENCY_MS.observe(result.inference_time_ms)
        END_TO_END_LATENCY_MS.observe(e2e_ms)
        for det in result.detections:
            DEFECTS_DETECTED.labels(class_name=det.class_name).inc()

        return _build_prediction_response(
            request_id=uuid.uuid4().hex[:12],
            image_bgr=image_bgr,
            result=result,
            include_annotated=include_annotated,
            e2e_ms=e2e_ms,
        )

    @app.post("/predict/annotated", tags=["Inference"])
    async def predict_annotated(
        file: Annotated[UploadFile, File(description="PCB image file (JPEG/PNG)")],
        conf: Annotated[float | None, Query(ge=0.01, le=0.99)] = None,
        iou: Annotated[float | None, Query(ge=0.05, le=0.95)] = None,
    ) -> Response:
        """Run inspection and return the annotated JPEG image directly."""
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        image_bgr = _decode_image_bytes(raw_bytes)
        engine = _get_engine()
        result = engine.predict(image_bgr, conf_threshold=conf, iou_threshold=iou)
        annotated = render_annotated_image(image_bgr, result)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode annotated image.")

        REQUEST_COUNT.labels(endpoint="/predict/annotated", qa_status=result.qa_status).inc()
        INFERENCE_LATENCY_MS.observe(result.inference_time_ms)
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={
                "X-QA-Status": result.qa_status,
                "X-Defect-Count": str(len(result.detections)),
                "X-Inference-Ms": f"{result.inference_time_ms:.2f}",
            },
        )

    @app.post("/batch-predict", response_model=BatchPredictionResponse, tags=["Inference"])
    async def batch_predict(
        files: Annotated[list[UploadFile], File(description="Multiple PCB images")],
        conf: Annotated[float | None, Query(ge=0.01, le=0.99)] = None,
        iou: Annotated[float | None, Query(ge=0.05, le=0.95)] = None,
    ) -> BatchPredictionResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")
        if len(files) > app_settings.max_batch_size:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size exceeds limit ({app_settings.max_batch_size}).",
            )

        batch_start = time.perf_counter()
        engine = _get_engine()
        responses: list[PredictionResponse] = []
        passed = 0
        failed = 0

        for upload in files:
            item_start = time.perf_counter()
            raw_bytes = await upload.read()
            image_bgr = _decode_image_bytes(raw_bytes)
            result = engine.predict(image_bgr, conf_threshold=conf, iou_threshold=iou)
            item_ms = (time.perf_counter() - item_start) * 1000.0
            if result.qa_status == "PASS":
                passed += 1
            else:
                failed += 1
            responses.append(
                _build_prediction_response(
                    request_id=uuid.uuid4().hex[:12],
                    image_bgr=image_bgr,
                    result=result,
                    include_annotated=False,
                    e2e_ms=item_ms,
                )
            )

        total_ms = round((time.perf_counter() - batch_start) * 1000.0, 2)
        return BatchPredictionResponse(
            total_images=len(responses),
            passed=passed,
            failed=failed,
            total_time_ms=total_ms,
            results=responses,
        )

    return app


app = create_app()
