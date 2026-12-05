"""Prometheus observability metrics for the inference service."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "vision_inspect_requests_total",
    "Total inference requests processed",
    ["endpoint", "qa_status"],
)

DEFECTS_DETECTED = Counter(
    "vision_inspect_defects_detected_total",
    "Total defects detected grouped by class",
    ["class_name"],
)

INFERENCE_LATENCY_MS = Histogram(
    "vision_inspect_inference_latency_ms",
    "Model inference latency in milliseconds",
    buckets=(2, 5, 10, 20, 35, 50, 75, 100, 150, 250, 500, 1000),
)

END_TO_END_LATENCY_MS = Histogram(
    "vision_inspect_e2e_latency_ms",
    "End-to-end request latency in milliseconds",
    buckets=(5, 10, 20, 40, 75, 120, 200, 350, 600, 1200),
)

PROCESS_MEMORY_MB = Gauge(
    "vision_inspect_process_memory_mb",
    "Current API process RSS memory usage in MB",
)
