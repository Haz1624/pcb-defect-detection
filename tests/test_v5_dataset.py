"""Unit tests for v5.0 dataset cleaning, semantic class remapping, and leak-free oversampling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vision_inspect.data.prepare_v5_colab_dataset import (
    CLASS_TO_ID,
    KEREMBERKE_CLASS_MAP,
    KUBEEDGE_CLASS_MAP,
    _ensure_val_class_coverage,
    _oversample_rare_train_classes,
    is_dark_empty_frame,
    remap_yolo_label_lines,
)


def _write_solid_img(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 64, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_dark_empty_frame_filter(tmp_path: Path) -> None:
    black_img = tmp_path / "black.jpg"
    bright_img = tmp_path / "bright.jpg"
    dark_solder_img = tmp_path / "dark_solder.jpg"
    _write_solid_img(black_img, 5)
    _write_solid_img(bright_img, 120)
    _write_solid_img(dark_solder_img, 18)

    assert is_dark_empty_frame(black_img, has_labels=False) is True
    assert is_dark_empty_frame(black_img, has_labels=True) is True  # completely dead frame (< 8)
    assert is_dark_empty_frame(dark_solder_img, has_labels=False) is True
    assert is_dark_empty_frame(dark_solder_img, has_labels=True) is False
    assert is_dark_empty_frame(bright_img, has_labels=False) is False


def test_semantic_class_remapping() -> None:
    kb_lines = [
        "0 0.5 0.5 0.2 0.2",  # dry_joint -> insufficient_solder (0)
        "2 0.3 0.4 0.1 0.1",  # pcb_damage -> physical_damage (7)
        "3 0.7 0.7 0.2 0.1",  # short_circuit -> solder_bridge (2)
        "1 0.1 0.1 0.0 0.1",  # degenerate zero-width -> dropped
    ]
    mapped_kb = remap_yolo_label_lines(kb_lines, class_map=KEREMBERKE_CLASS_MAP)
    assert len(mapped_kb) == 3
    assert [int(x.split()[0]) for x in mapped_kb] == [
        CLASS_TO_ID["insufficient_solder"],
        CLASS_TO_ID["physical_damage"],
        CLASS_TO_ID["solder_bridge"],
    ]

    ke_lines = ["0 0.5 0.5 0.2 0.2", "1 0.2 0.3 0.1 0.2"]
    mapped_ke = remap_yolo_label_lines(ke_lines, class_map=KUBEEDGE_CLASS_MAP)
    assert [int(x.split()[0]) for x in mapped_ke] == [
        CLASS_TO_ID["insufficient_solder"],
        CLASS_TO_ID["solder_bridge"],
    ]


def test_oversampling_and_val_coverage_no_leakage(tmp_path: Path) -> None:
    for sp in ("train", "val"):
        (tmp_path / "images" / sp).mkdir(parents=True)
        (tmp_path / "labels" / sp).mkdir(parents=True)

    # Create 10 oxidation train images and 2 burn train images, plus 1 val image without oxidation
    for i in range(10):
        _write_solid_img(tmp_path / "images" / "train" / f"ox_{i}.jpg", 110)
        (tmp_path / "labels" / "train" / f"ox_{i}.txt").write_text(
            f"{CLASS_TO_ID['oxidation']} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
    for i in range(2):
        _write_solid_img(tmp_path / "images" / "train" / f"burn_{i}.jpg", 110)
        (tmp_path / "labels" / "train" / f"burn_{i}.txt").write_text(
            f"{CLASS_TO_ID['burn']} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
    _write_solid_img(tmp_path / "images" / "val" / "val_0.jpg", 110)
    (tmp_path / "labels" / "val" / "val_0.txt").write_text(
        f"{CLASS_TO_ID['solder_bridge']} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )

    moved = _ensure_val_class_coverage(tmp_path, "oxidation")
    assert moved == 1
    assert len(list((tmp_path / "images" / "val").glob("*.jpg"))) == 2

    added = _oversample_rare_train_classes(tmp_path, {"burn": 3})
    assert added == 4  # 2 burn images * (3 - 1) copies
    # Ensure val split was never touched by oversampling
    assert len(list((tmp_path / "images" / "val").glob("*.jpg"))) == 2
