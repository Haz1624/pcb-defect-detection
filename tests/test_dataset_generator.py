"""Unit tests for the procedural PCB dataset generator."""

from __future__ import annotations

from pathlib import Path

from vision_inspect.config import DEFAULT_CLASSES
from vision_inspect.data.generate_pcb_dataset import generate_pcb_sample, generate_yolo_dataset


def test_generate_single_defective_sample() -> None:
    img, boxes = generate_pcb_sample(img_size=640, seed=101, min_defects=2, max_defects=4)
    assert img.shape == (640, 640, 3)
    assert 1 <= len(boxes) <= 4
    for box in boxes:
        assert 0 <= box.class_id < len(DEFAULT_CLASSES)
        assert 0 <= box.x1 < box.x2 <= 640
        assert 0 <= box.y1 < box.y2 <= 640


def test_generate_clean_sample_has_no_defects() -> None:
    img, boxes = generate_pcb_sample(img_size=320, seed=202, defect_free=True)
    assert img.shape == (320, 320, 3)
    assert boxes == []


def test_generate_yolo_dataset_structure(tmp_path: Path) -> None:
    data_yaml = generate_yolo_dataset(
        output_dir=tmp_path / "pcb_ds",
        num_train=6,
        num_val=2,
        num_test=2,
        img_size=320,
        seed=7,
    )
    assert data_yaml.exists()
    assert len(list((tmp_path / "pcb_ds" / "images" / "train").glob("*.jpg"))) == 6
    assert len(list((tmp_path / "pcb_ds" / "labels" / "val").glob("*.txt"))) == 2
    assert (tmp_path / "pcb_ds" / "dataset_summary.json").exists()
