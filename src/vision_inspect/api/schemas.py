"""Pydantic schemas for VisionInspect AI REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(min_length=4, max_length=4, description="[x1, y1, x2, y2]")


class LatencyBreakdown(BaseModel):
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


class PredictionResponse(BaseModel):
    request_id: str
    qa_status: str = Field(description="PASS or FAIL according to QA policy")
    defect_count: int
    critical_defects: list[str]
    detections: list[DetectionItem]
    image_size: dict[str, int]
    latency: LatencyBreakdown
    engine_mode: str
    annotated_image_base64: str | None = None


class BatchPredictionResponse(BaseModel):
    total_images: int
    passed: int
    failed: int
    total_time_ms: float
    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    ready: bool
    engine_mode: str
    active_providers: list[str]
    model_loaded: bool
    model_version: str
    uptime_sec: float
    system: dict[str, float | str]
