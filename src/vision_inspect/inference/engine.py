"""Pure ONNX Runtime High-Performance Object Detection Engine.

Designed for production deployment with zero PyTorch runtime dependency.
Features aspect-ratio-preserving letterbox preprocessing, vectorized NumPy NMS,
automatic CUDA/CPU ExecutionProvider selection, startup warmup, and a transparent
fallback CV inspection mode when model weights have not been exported yet.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from vision_inspect.config import DEFAULT_CLASSES, PROJECT_ROOT, ServingSettings


@dataclass(frozen=True)
class Detection:
    """Single detected defect bounding box in original image coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 2) for v in self.bbox],
        }


@dataclass(frozen=True)
class InferenceResult:
    """Complete inspection result for one image."""

    detections: list[Detection]
    qa_status: str  # "PASS" or "FAIL"
    critical_defects: list[str]
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float
    image_width: int
    image_height: int
    engine_mode: str


def preprocess_image(
    image_bgr: np.ndarray,
    target_size: int = 640,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize image with aspect-ratio-preserving letterbox and convert to NCHW float32."""
    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0

    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    nchw = np.ascontiguousarray(chw[None, ...])
    return nchw, scale, (pad_w, pad_h)


def compute_iou_matrix(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1,y1,x2,y2] box and an array of boxes."""
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter_area = inter_w * inter_h

    area_box = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_boxes = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_box + area_boxes - inter_area
    return inter_area / np.maximum(union, 1e-6)


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
) -> list[int]:
    """Class-aware Non-Maximum Suppression implemented in pure NumPy."""
    if len(boxes) == 0:
        return []

    keep_indices: list[int] = []
    for cls_id in np.unique(class_ids):
        cls_mask = np.where(class_ids == cls_id)[0]
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        order = np.argsort(cls_scores)[::-1]

        while order.size > 0:
            best = order[0]
            keep_indices.append(int(cls_mask[best]))
            if order.size == 1:
                break
            ious = compute_iou_matrix(cls_boxes[best], cls_boxes[order[1:]])
            remaining = np.where(ious <= iou_threshold)[0]
            order = order[remaining + 1]

    keep_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return keep_indices


def postprocess_yolo_output(
    raw_output: np.ndarray,
    scale: float,
    pad: tuple[float, float],
    orig_shape: tuple[int, int],
    class_names: list[str],
    conf_threshold: float,
    iou_threshold: float,
) -> list[Detection]:
    """Decode YOLOv8/YOLO11 ONNX output tensor [1, 4+C, N] into Detection objects."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        return []

    # Normalize layout to [num_anchors, 4 + num_classes]
    expected_features = 4 + len(class_names)
    if preds.shape[0] == expected_features and preds.shape[1] != expected_features:
        preds = preds.T
    elif preds.shape[1] != expected_features and preds.shape[0] < preds.shape[1]:
        preds = preds.T

    if preds.shape[1] < 5:
        return []

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Convert center xywh -> corner xyxy in letterboxed space
    boxes_xyxy = np.empty_like(boxes_xywh)
    boxes_xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
    boxes_xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
    boxes_xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
    boxes_xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0

    # Undo letterbox padding and scaling back to original image pixels
    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape
    boxes_xyxy[:, [0, 2]] = np.clip((boxes_xyxy[:, [0, 2]] - pad_w) / scale, 0, orig_w)
    boxes_xyxy[:, [1, 3]] = np.clip((boxes_xyxy[:, [1, 3]] - pad_h) / scale, 0, orig_h)

    keep = non_max_suppression(boxes_xyxy, scores, class_ids, iou_threshold=iou_threshold)
    detections: list[Detection] = []
    for idx in keep:
        cid = int(class_ids[idx])
        cname = class_names[cid] if cid < len(class_names) else f"class_{cid}"
        b = boxes_xyxy[idx]
        detections.append(
            Detection(
                class_id=cid,
                class_name=cname,
                confidence=float(scores[idx]),
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            )
        )
    return detections


class VisionInspectionEngine:
    """Thread-safe ONNX Runtime defect detection engine with hardware-aware setup."""

    def __init__(self, settings: ServingSettings) -> None:
        self.settings = settings
        self.class_names = list(settings.classes or DEFAULT_CLASSES)
        self.critical_classes = set(settings.critical_classes)
        self.session: ort.InferenceSession | None = None
        self.input_name: str | None = None
        self.active_providers: list[str] = []
        self.engine_mode: str = "uninitialized"

        resolved_path = Path(settings.model_path)
        if not resolved_path.is_absolute():
            resolved_path = PROJECT_ROOT / resolved_path
        self.model_path = resolved_path

        self._load_session()

    def _select_providers(self) -> list[str]:
        available = ort.get_available_providers()
        requested = self.settings.device.lower()
        if requested == "cpu":
            return ["CPUExecutionProvider"]
        if requested == "cuda":
            if "CUDAExecutionProvider" in available:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]
        # "auto"
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    def _load_session(self) -> None:
        if not self.model_path.exists():
            # Transparent demo mode so the API & dashboard work before model training/export
            self.engine_mode = "demo_cv_fallback"
            self.active_providers = ["OpenCV-Heuristic-Demo"]
            return

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = self._select_providers()

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.active_providers = self.session.get_providers()
        self.engine_mode = "onnxruntime"

        # Warmup inference runs to eliminate first-request JIT overhead
        dummy = np.zeros((1, 3, self.settings.img_size, self.settings.img_size), dtype=np.float32)
        for _ in range(self.settings.warmup_runs):
            self.session.run(None, {self.input_name: dummy})

    @property
    def is_ready(self) -> bool:
        return self.engine_mode in {"onnxruntime", "demo_cv_fallback"}

    def _fallback_cv_detect(self, image_bgr: np.ndarray, conf_threshold: float) -> list[Detection]:
        """Lightweight OpenCV contour detector used ONLY when no ONNX weights exist yet."""
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        # Detect bright metallic/copper anomalies on PCB solder mask for demo purposes
        mask = cv2.inRange(hsv, np.array([14, 90, 150]), np.array([34, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 180 <= area <= 2500:
                x, y, w, h = cv2.boundingRect(cnt)
                conf = min(0.92, 0.55 + (area / 5000.0))
                if conf >= conf_threshold:
                    detections.append(
                        Detection(
                            class_id=4,
                            class_name="spurious_copper",
                            confidence=float(conf),
                            bbox=(float(x), float(y), float(x + w), float(y + h)),
                        )
                    )
        return detections[:6]

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> InferenceResult:
        """Run end-to-end preprocessing, inference, postprocessing, and QA gating."""
        conf = conf_threshold if conf_threshold is not None else self.settings.conf_threshold
        iou = iou_threshold if iou_threshold is not None else self.settings.iou_threshold
        orig_h, orig_w = image_bgr.shape[:2]

        t0 = time.perf_counter()
        tensor, scale, pad = preprocess_image(image_bgr, self.settings.img_size)
        t1 = time.perf_counter()

        if self.session is not None and self.input_name is not None:
            outputs = self.session.run(None, {self.input_name: tensor})
            t2 = time.perf_counter()
            detections = postprocess_yolo_output(
                raw_output=outputs[0],
                scale=scale,
                pad=pad,
                orig_shape=(orig_h, orig_w),
                class_names=self.class_names,
                conf_threshold=conf,
                iou_threshold=iou,
            )
            t3 = time.perf_counter()
        else:
            detections = self._fallback_cv_detect(image_bgr, conf_threshold=conf)
            t2 = time.perf_counter()
            t3 = t2

        critical_found = sorted(
            {d.class_name for d in detections if d.class_name in self.critical_classes}
        )
        qa_status = (
            "FAIL"
            if (len(detections) > self.settings.max_allowed_defects or len(critical_found) > 0)
            else "PASS"
        )

        return InferenceResult(
            detections=detections,
            qa_status=qa_status,
            critical_defects=critical_found,
            preprocess_time_ms=round((t1 - t0) * 1000.0, 2),
            inference_time_ms=round((t2 - t1) * 1000.0, 2),
            postprocess_time_ms=round((t3 - t2) * 1000.0, 2),
            image_width=orig_w,
            image_height=orig_h,
            engine_mode=self.engine_mode,
        )

    def metadata(self) -> dict[str, Any]:
        """Return runtime metadata for /health and /model/info endpoints."""
        model_size_mb = (
            round(self.model_path.stat().st_size / (1024 * 1024), 2)
            if self.model_path.exists()
            else 0.0
        )
        return {
            "model_version": self.settings.model_version,
            "model_path": str(self.model_path),
            "model_loaded": self.model_path.exists(),
            "model_size_mb": model_size_mb,
            "engine_mode": self.engine_mode,
            "active_providers": self.active_providers,
            "input_size": self.settings.img_size,
            "conf_threshold": self.settings.conf_threshold,
            "iou_threshold": self.settings.iou_threshold,
            "classes": self.class_names,
            "critical_classes": sorted(self.critical_classes),
        }
