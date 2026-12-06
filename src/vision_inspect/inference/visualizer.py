"""Annotated image visualization utilities for QA defect overlays."""

from __future__ import annotations

import cv2
import numpy as np

from vision_inspect.inference.engine import InferenceResult

# Distinct high-contrast BGR colors per defect class (Real 9-class Solder + Legacy)
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "insufficient_solder": (0, 215, 255),    # Amber
    "excess_solder": (255, 180, 0),          # Sky Blue
    "solder_bridge": (0, 0, 255),            # Crimson (Critical)
    "solder_void": (255, 110, 210),          # Magenta
    "missing_component": (0, 120, 255),      # Orange (Critical)
    "shifted_component": (0, 230, 140),      # Mint Green
    "burn": (35, 35, 220),                   # Deep Red (Critical)
    "physical_damage": (60, 80, 255),        # Coral Red (Critical)
    "oxidation": (180, 220, 60),             # Teal
    "dry_joint": (0, 215, 255),
    "incorrect_installation": (0, 140, 255),
    "pcb_damage": (45, 45, 245),
    "short_circuit": (0, 0, 255),
    "missing_hole": (0, 215, 255),
    "mouse_bite": (255, 165, 0),
    "open_circuit": (45, 45, 245),
    "spurious_copper": (255, 100, 200),
}


def render_annotated_image(image_bgr: np.ndarray, result: InferenceResult) -> np.ndarray:
    """Draw color-coded bounding boxes, confidence tags, and QA banner onto image."""
    canvas = image_bgr.copy()

    for det in result.detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        color = CLASS_COLORS.get(det.class_name, (0, 255, 180))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        top_y = max(y1, th + 8)
        cv2.rectangle(
            canvas,
            (x1, top_y - th - 6),
            (x1 + tw + 8, top_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 4, top_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Top-left QA status badge
    status_color = (40, 190, 80) if result.qa_status == "PASS" else (40, 50, 235)
    badge = f"QA: {result.qa_status} | Defects: {len(result.detections)} | {result.inference_time_ms:.1f}ms"
    (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(canvas, (10, 10), (22 + bw, 22 + bh), status_color, -1)
    cv2.putText(
        canvas,
        badge,
        (16, 16 + bh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas
