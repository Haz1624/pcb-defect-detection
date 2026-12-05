"""Unit tests for ONNX preprocessing, NMS, and postprocessing."""

from __future__ import annotations

import numpy as np

from vision_inspect.config import DEFAULT_CLASSES, ServingSettings
from vision_inspect.inference.engine import (
    VisionInspectionEngine,
    non_max_suppression,
    postprocess_yolo_output,
    preprocess_image,
)


def test_preprocess_letterbox_shape_and_range() -> None:
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    tensor, scale, pad = preprocess_image(img, target_size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert abs(scale - 1.0) < 1e-6
    assert pad == (0.0, 80.0)


def test_non_max_suppression_removes_duplicate_overlap() -> None:
    boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],
            [104.0, 102.0, 198.0, 199.0],  # high IoU duplicate of box 0
            [350.0, 350.0, 420.0, 420.0],  # distinct box
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.78, 0.85], dtype=np.float32)
    class_ids = np.array([2, 2, 2], dtype=np.int64)

    kept = non_max_suppression(boxes, scores, class_ids, iou_threshold=0.45)
    assert kept == [0, 2]


def test_postprocess_yolo_output_decodes_boxes() -> None:
    num_classes = len(DEFAULT_CLASSES)
    raw = np.zeros((1, 4 + num_classes, 2), dtype=np.float32)
    # Anchor 0: strong open_circuit (class 2) at center (320, 320), size (60, 40)
    raw[0, 0:4, 0] = [320.0, 320.0, 60.0, 40.0]
    raw[0, 4 + 2, 0] = 0.88
    # Anchor 1: below threshold
    raw[0, 0:4, 1] = [100.0, 100.0, 20.0, 20.0]
    raw[0, 4 + 0, 1] = 0.12

    dets = postprocess_yolo_output(
        raw_output=raw,
        scale=1.0,
        pad=(0.0, 0.0),
        orig_shape=(640, 640),
        class_names=DEFAULT_CLASSES,
        conf_threshold=0.35,
        iou_threshold=0.45,
    )
    assert len(dets) == 1
    assert dets[0].class_name == "open_circuit"
    assert abs(dets[0].confidence - 0.88) < 1e-4
    assert dets[0].bbox == (290.0, 300.0, 350.0, 340.0)


def test_engine_demo_fallback_runs_without_weights(tmp_path) -> None:
    settings = ServingSettings(model_path=str(tmp_path / "missing.onnx"), device="cpu")
    engine = VisionInspectionEngine(settings)
    assert engine.is_ready
    assert engine.engine_mode == "demo_cv_fallback"

    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    result = engine.predict(blank)
    assert result.qa_status == "PASS"
    assert result.detections == []
