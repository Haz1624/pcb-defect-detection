"""Procedural Industrial PCB Defect Dataset Generator (YOLO Format).

Generates realistic Printed Circuit Board (PCB) images with copper traces, solder vias,
SMD IC packages, silkscreen labels, lighting gradients, and 6 distinct manufacturing
defect classes so users can train, evaluate, export, and benchmark immediately without
manual dataset wrangling. Also compatible with external datasets (e.g., PKU-Market-PCB).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from vision_inspect.config import DEFAULT_CLASSES, PROJECT_ROOT, load_yaml_config


@dataclass(frozen=True)
class GroundTruthBox:
    """Ground-truth defect bounding box in pixel coordinates."""

    class_id: int
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int

    def to_yolo(self, width: int, height: int) -> str:
        """Convert pixel box to normalized YOLO label string."""
        cx = ((self.x1 + self.x2) / 2.0) / width
        cy = ((self.y1 + self.y2) / 2.0) / height
        bw = (self.x2 - self.x1) / width
        bh = (self.y2 - self.y1) / height
        return f"{self.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _clamp_box(x1: int, y1: int, x2: int, y2: int, img_size: int) -> tuple[int, int, int, int]:
    return (
        max(2, min(img_size - 3, x1)),
        max(2, min(img_size - 3, y1)),
        max(3, min(img_size - 2, x2)),
        max(3, min(img_size - 2, y2)),
    )


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 12) -> bool:
    return not (
        a[2] + pad < b[0]
        or b[2] + pad < a[0]
        or a[3] + pad < b[1]
        or b[3] + pad < a[1]
    )


def generate_pcb_sample(
    img_size: int = 640,
    seed: int | None = None,
    min_defects: int = 1,
    max_defects: int = 4,
    defect_free: bool = False,
) -> tuple[np.ndarray, list[GroundTruthBox]]:
    """Synthesize a single PCB inspection image and its ground-truth defect boxes.

    Returns:
        Tuple of (BGR uint8 numpy image, list of GroundTruthBox).
    """
    rng = np.random.default_rng(seed)

    # Solder mask color palette (classic green, dark emerald, deep navy variants)
    mask_palettes = [
        (36, 92, 32),   # Classic PCB green (BGR)
        (44, 108, 38),  # Bright industrial green
        (30, 76, 28),   # Dark matte green
        (78, 52, 24),   # Navy solder mask
    ]
    base_bgr = np.array(mask_palettes[int(rng.integers(0, len(mask_palettes)))], dtype=np.float32)

    # Create textured FR-4 substrate background
    img = np.full((img_size, img_size, 3), base_bgr, dtype=np.float32)

    # Subtle fiberglass grid pattern
    grid_step = 8
    img[::grid_step, :, :] *= 0.96
    img[:, ::grid_step, :] *= 0.96

    # Gentle illumination gradient (simulates industrial ring-light camera rig)
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    cx_light = float(rng.uniform(0.25, 0.75)) * img_size
    cy_light = float(rng.uniform(0.25, 0.75)) * img_size
    dist = np.sqrt((xx - cx_light) ** 2 + (yy - cy_light) ** 2) / (img_size * 1.1)
    vignette = np.clip(1.08 - 0.25 * dist, 0.78, 1.12)[..., None]
    img = np.clip(img * vignette, 0, 255).astype(np.uint8)

    # Color definitions (BGR)
    trace_color = (72, 168, 78) if base_bgr[1] > base_bgr[0] else (128, 110, 62)
    copper_bright = (76, 178, 214)  # Exposed gold/copper finish
    solder_silver = (205, 210, 214)
    ic_body = (34, 36, 40)
    silk_white = (228, 232, 235)
    drill_dark = (14, 18, 16)

    # Draw horizontal & vertical routing buses (track candidate segments for defects)
    h_tracks: list[tuple[int, int, int, int]] = []  # (y, x_start, x_end, thickness)
    spacing = img_size // 11
    for i in range(1, 10):
        y = i * spacing + int(rng.integers(-6, 7))
        x_start = int(rng.integers(24, 70))
        x_end = img_size - int(rng.integers(24, 70))
        thickness = int(rng.integers(5, 8))
        cv2.line(img, (x_start, y), (x_end, y), trace_color, thickness, lineType=cv2.LINE_AA)
        h_tracks.append((y, x_start, x_end, thickness))

        # Draw end vias (normal copper ring + drilled dark hole)
        for vx in (x_start, x_end):
            cv2.circle(img, (vx, y), 9, copper_bright, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, (vx, y), 4, drill_dark, -1, lineType=cv2.LINE_AA)

    # Draw vertical interconnect traces
    for i in range(2, 9, 2):
        x = i * spacing + int(rng.integers(-8, 9))
        y1 = int(rng.integers(45, 110))
        y2 = img_size - int(rng.integers(45, 110))
        cv2.line(img, (x, y1), (x, y2), trace_color, 5, lineType=cv2.LINE_AA)
        cv2.circle(img, (x, y1), 8, copper_bright, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (x, y1), 4, drill_dark, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (x, y2), 8, copper_bright, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (x, y2), 4, drill_dark, -1, lineType=cv2.LINE_AA)

    occupied_regions: list[tuple[int, int, int, int]] = []

    # Place 2-3 healthy SMD IC packages
    num_ics = int(rng.integers(2, 4))
    for ic_idx in range(num_ics):
        w = int(rng.integers(64, 92))
        h = int(rng.integers(48, 72))
        for _ in range(15):
            x1 = int(rng.integers(75, img_size - w - 75))
            y1 = int(rng.integers(75, img_size - h - 75))
            box = (x1 - 12, y1 - 12, x1 + w + 12, y1 + h + 12)
            if not any(_boxes_overlap(box, occ, pad=18) for occ in occupied_regions):
                occupied_regions.append(box)
                # Gull-wing metallic pins
                pin_count = max(4, w // 14)
                for p in range(pin_count):
                    px = x1 + 7 + int(p * (w - 14) / max(1, pin_count - 1))
                    cv2.rectangle(img, (px - 2, y1 - 9), (px + 2, y1), solder_silver, -1)
                    cv2.rectangle(img, (px - 2, y1 + h), (px + 2, y1 + h + 9), solder_silver, -1)
                # IC package body & silkscreen label
                cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), ic_body, -1)
                cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), (70, 74, 80), 1)
                cv2.circle(img, (x1 + 9, y1 + 9), 3, (125, 130, 135), -1)  # Pin-1 dot
                cv2.putText(
                    img,
                    f"U{ic_idx + 1}",
                    (x1 + 14, y1 + h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    silk_white,
                    1,
                    cv2.LINE_AA,
                )
                break

    # Silkscreen board revision stamp
    cv2.putText(
        img,
        "REV-4.2 PCB-QC",
        (18, img_size - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        silk_white,
        1,
        cv2.LINE_AA,
    )

    annotations: list[GroundTruthBox] = []
    if defect_free:
        noise = rng.normal(0, 3.0, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img, annotations

    # Inject industrial defects
    num_defects = int(rng.integers(min_defects, max_defects + 1))
    chosen_classes = rng.choice(len(DEFAULT_CLASSES), size=num_defects, replace=True)

    for cls_id_np in chosen_classes:
        cls_id = int(cls_id_np)
        cls_name = DEFAULT_CLASSES[cls_id]

        for _attempt in range(25):
            if cls_name == "missing_hole":
                # Undrilled solid pad (bright copper circle missing dark drill hole + red-copper center)
                y, x_start, x_end, _ = h_tracks[int(rng.integers(0, len(h_tracks)))]
                cx = int(rng.integers(x_start + 35, x_end - 35))
                cy = y
                box = _clamp_box(cx - 18, cy - 18, cx + 18, cy + 18, img_size)
                if any(_boxes_overlap(box, occ, pad=8) for occ in occupied_regions):
                    continue
                cv2.circle(img, (cx, cy), 12, copper_bright, -1, lineType=cv2.LINE_AA)
                cv2.circle(img, (cx, cy), 6, (95, 195, 232), -1, lineType=cv2.LINE_AA)
                cv2.circle(img, (cx, cy), 12, (48, 128, 162), 2, lineType=cv2.LINE_AA)

            elif cls_name == "mouse_bite":
                # Jagged circular notches chewed out along a trace edge
                y, x_start, x_end, thickness = h_tracks[int(rng.integers(0, len(h_tracks)))]
                cx = int(rng.integers(x_start + 40, x_end - 40))
                cy = y
                box = _clamp_box(cx - 22, cy - 18, cx + 22, cy + 18, img_size)
                if any(_boxes_overlap(box, occ, pad=8) for occ in occupied_regions):
                    continue
                bite_color = tuple(int(c * 0.72) for c in base_bgr)
                for offset in (-10, -3, 4, 11):
                    r = int(rng.integers(4, 7))
                    cv2.circle(img, (cx + offset, cy - thickness // 2), r, bite_color, -1)
                    cv2.circle(img, (cx + offset, cy - thickness // 2), r, (24, 48, 22), 1)

            elif cls_name == "open_circuit":
                # Clean dark fracture severing a copper trace with exposed frayed ends
                y, x_start, x_end, thickness = h_tracks[int(rng.integers(0, len(h_tracks)))]
                cx = int(rng.integers(x_start + 45, x_end - 45))
                cy = y
                box = _clamp_box(cx - 22, cy - 18, cx + 22, cy + 18, img_size)
                if any(_boxes_overlap(box, occ, pad=8) for occ in occupied_regions):
                    continue
                gap = int(rng.integers(14, 22))
                mask_fill = tuple(int(c) for c in base_bgr)
                cv2.rectangle(
                    img,
                    (cx - gap // 2, cy - thickness - 2),
                    (cx + gap // 2, cy + thickness + 2),
                    mask_fill,
                    -1,
                )
                # Subtle scorch / cut edges at fracture ends
                cv2.line(img, (cx - gap // 2, cy - thickness), (cx - gap // 2, cy + thickness), (22, 34, 22), 2)
                cv2.line(img, (cx + gap // 2, cy - thickness), (cx + gap // 2, cy + thickness), (22, 34, 22), 2)

            elif cls_name == "short_circuit":
                # Unwanted metallic solder/copper bridge shorting two adjacent horizontal tracks
                idx = int(rng.integers(0, len(h_tracks) - 1))
                y1, xs1, xe1, _ = h_tracks[idx]
                y2, xs2, xe2, _ = h_tracks[idx + 1]
                lo = max(xs1, xs2) + 40
                hi = min(xe1, xe2) - 40
                if hi <= lo:
                    continue
                cx = int(rng.integers(lo, hi))
                box = _clamp_box(cx - 20, min(y1, y2) - 8, cx + 20, max(y1, y2) + 8, img_size)
                if any(_boxes_overlap(box, occ, pad=8) for occ in occupied_regions):
                    continue
                pts = np.array(
                    [
                        [cx - 4, y1],
                        [cx + int(rng.integers(-6, 7)), (y1 + y2) // 2],
                        [cx + 4, y2],
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(img, [pts], False, solder_silver, 7, lineType=cv2.LINE_AA)
                cv2.polylines(img, [pts], False, copper_bright, 3, lineType=cv2.LINE_AA)

            elif cls_name == "spurious_copper":
                # Stray irregular copper polygon sitting on open solder mask
                cx = int(rng.integers(70, img_size - 70))
                cy = int(rng.integers(70, img_size - 70))
                radius = int(rng.integers(12, 20))
                box = _clamp_box(cx - radius - 6, cy - radius - 6, cx + radius + 6, cy + radius + 6, img_size)
                if any(_boxes_overlap(box, occ, pad=8) for occ in occupied_regions):
                    continue
                angles = np.linspace(0, 2 * np.pi, 9, endpoint=False)
                radii = rng.uniform(radius * 0.65, radius * 1.15, size=len(angles))
                poly = np.stack(
                    [cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1
                ).astype(np.int32)
                cv2.fillPoly(img, [poly], copper_bright, lineType=cv2.LINE_AA)
                cv2.polylines(img, [poly], True, (52, 130, 175), 2, lineType=cv2.LINE_AA)

            else:  # missing_component
                # Empty silkscreen component outline with unpopulated shiny solder pads
                w, h = 44, 24
                cx = int(rng.integers(85, img_size - 85))
                cy = int(rng.integers(85, img_size - 85))
                x1, y1, x2, y2 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
                box = _clamp_box(x1 - 8, y1 - 8, x2 + 8, y2 + 8, img_size)
                if any(_boxes_overlap(box, occ, pad=10) for occ in occupied_regions):
                    continue
                # Exposed solder pads on left and right without component body
                cv2.rectangle(img, (x1 + 2, y1 + 3), (x1 + 12, y2 - 3), solder_silver, -1)
                cv2.rectangle(img, (x2 - 12, y1 + 3), (x2 - 2, y2 - 3), solder_silver, -1)
                # Empty dashed-style silkscreen perimeter + X marker hint
                cv2.rectangle(img, (x1, y1), (x2, y2), silk_white, 1)
                cv2.putText(
                    img,
                    "R?",
                    (cx - 9, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    silk_white,
                    1,
                    cv2.LINE_AA,
                )

            occupied_regions.append(box)
            annotations.append(
                GroundTruthBox(
                    class_id=cls_id,
                    class_name=cls_name,
                    x1=box[0],
                    y1=box[1],
                    x2=box[2],
                    y2=box[3],
                )
            )
            break

    # Add realistic camera sensor noise
    noise = rng.normal(0, 3.2, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, annotations


def generate_yolo_dataset(
    output_dir: str | Path,
    num_train: int = 300,
    num_val: int = 60,
    num_test: int = 40,
    img_size: int = 640,
    seed: int = 42,
) -> Path:
    """Generate a full YOLO-formatted PCB defect dataset (train/val/test + data.yaml)."""
    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    splits = {"train": num_train, "val": num_val, "test": num_test}
    class_counts = {name: 0 for name in DEFAULT_CLASSES}
    total_images = 0
    defect_free_images = 0

    for split_name, count in splits.items():
        img_dir = out_path / "images" / split_name
        lbl_dir = out_path / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            sample_seed = seed * 10000 + hash(split_name) % 997 + idx
            # Include ~10% defect-free PASS boards for realistic negative sampling
            is_clean = (idx % 10 == 9)
            image, boxes = generate_pcb_sample(
                img_size=img_size,
                seed=sample_seed,
                defect_free=is_clean,
            )
            stem = f"pcb_{split_name}_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            label_lines = [b.to_yolo(img_size, img_size) for b in boxes]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(label_lines), encoding="utf-8")

            total_images += 1
            if not boxes:
                defect_free_images += 1
            for b in boxes:
                class_counts[b.class_name] += 1

    data_yaml_path = out_path / "data.yaml"
    data_yaml = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(DEFAULT_CLASSES),
        "names": {i: name for i, name in enumerate(DEFAULT_CLASSES)},
    }
    with data_yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    summary = {
        "dataset_path": str(out_path.resolve()),
        "image_size": img_size,
        "splits": splits,
        "total_images": total_images,
        "defect_free_images": defect_free_images,
        "class_distribution": class_counts,
        "seed": seed,
    }
    (out_path / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[Dataset] Generated {total_images} PCB images at: {out_path}")
    print(f"[Dataset] Class counts: {class_counts}")
    return data_yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic PCB defect dataset (YOLO format).")
    parser.add_argument("--config", type=str, default="configs/training.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-train", type=int, default=None)
    parser.add_argument("--num-val", type=int, default=None)
    parser.add_argument("--num-test", type=int, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    proj_cfg = cfg.get("project", {})

    generate_yolo_dataset(
        output_dir=args.output_dir or ds_cfg.get("output_dir", "data/pcb_synthetic"),
        num_train=args.num_train or ds_cfg.get("num_train", 300),
        num_val=args.num_val or ds_cfg.get("num_val", 60),
        num_test=args.num_test or ds_cfg.get("num_test", 40),
        img_size=args.img_size or ds_cfg.get("image_size", 640),
        seed=args.seed or proj_cfg.get("seed", 42),
    )


if __name__ == "__main__":
    main()
