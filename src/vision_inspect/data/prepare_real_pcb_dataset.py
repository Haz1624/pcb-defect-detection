"""Download and convert the real-world Hugging Face PCB Defect dataset to YOLO format.

Source dataset: keremberke/pcb-defect-segmentation (CC BY 4.0, Roboflow Universe)
Contains 189 real-world SMT/assembled PCB inspection photographs across 4 classes:
  0: dry_joint
  1: incorrect_installation
  2: pcb_damage
  3: short_circuit

Converts COCO `_annotations.coco.json` bounding boxes to YOLO format, writes
`data/pcb_real/data.yaml`, and copies held-out test images into `artifacts/samples/`
so the live QA dashboard can demonstrate inference on real unseen PCB photos.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import yaml

from vision_inspect.config import PROJECT_ROOT

HF_BASE_URL = "https://huggingface.co/datasets/keremberke/pcb-defect-segmentation/resolve/main/data"
SPLIT_URLS = {
    "train": f"{HF_BASE_URL}/train.zip",
    "val": f"{HF_BASE_URL}/valid.zip",
    "test": f"{HF_BASE_URL}/test.zip",
}

REAL_PCB_CLASSES = [
    "dry_joint",
    "incorrect_installation",
    "pcb_damage",
    "short_circuit",
]


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[RealData] Using cached archive: {dest.name}")
        return
    print(f"[RealData] Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "VisionInspectAI/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"[RealData] Saved {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")


def _convert_coco_split_to_yolo(
    extracted_dir: Path,
    img_out_dir: Path,
    lbl_out_dir: Path,
) -> tuple[int, dict[str, int]]:
    """Convert one COCO-annotated split directory to YOLO images/ and labels/."""
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    coco_files = list(extracted_dir.rglob("_annotations.coco.json"))
    if not coco_files:
        raise FileNotFoundError(f"Could not find _annotations.coco.json in {extracted_dir}")

    coco_path = coco_files[0]
    source_root = coco_path.parent
    coco = json.loads(coco_path.read_text(encoding="utf-8"))

    # Map COCO category_id -> normalized target class index (0..3)
    cat_id_to_yolo: dict[int, int] = {}
    for cat in coco.get("categories", []):
        name = str(cat["name"]).strip().lower().replace(" ", "_")
        if name in REAL_PCB_CLASSES:
            cat_id_to_yolo[int(cat["id"])] = REAL_PCB_CLASSES.index(name)

    anns_by_img: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    class_counts = {name: 0 for name in REAL_PCB_CLASSES}
    img_count = 0

    for img_info in coco.get("images", []):
        file_name = img_info["file_name"]
        src_img = source_root / file_name
        if not src_img.exists():
            continue

        width = float(img_info["width"])
        height = float(img_info["height"])
        if width <= 0 or height <= 0:
            continue

        dst_img = img_out_dir / src_img.name
        shutil.copy2(src_img, dst_img)

        yolo_lines: list[str] = []
        for ann in anns_by_img.get(int(img_info["id"]), []):
            cid = int(ann["category_id"])
            if cid not in cat_id_to_yolo:
                continue
            yolo_cls = cat_id_to_yolo[cid]
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            cx = max(0.0, min(1.0, (x + bw / 2.0) / width))
            cy = max(0.0, min(1.0, (y + bh / 2.0) / height))
            nw = max(0.0, min(1.0, bw / width))
            nh = max(0.0, min(1.0, bh / height))
            if nw > 0.001 and nh > 0.001:
                yolo_lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                class_counts[REAL_PCB_CLASSES[yolo_cls]] += 1

        (lbl_out_dir / f"{src_img.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
        img_count += 1

    return img_count, class_counts


def prepare_real_pcb_dataset(
    output_dir: str | Path = "data/pcb_real",
    samples_dir: str | Path = "artifacts/samples",
    num_demo_samples: int = 8,
) -> Path:
    """Download, extract, convert to YOLO, and export unseen real test samples."""
    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    raw_dir = out_path / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    total_counts = {name: 0 for name in REAL_PCB_CLASSES}
    split_sizes: dict[str, int] = {}

    for split_name, url in SPLIT_URLS.items():
        zip_path = raw_dir / f"{split_name}.zip"
        _download_file(url, zip_path)

        extract_dir = raw_dir / split_name
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        n_imgs, counts = _convert_coco_split_to_yolo(
            extracted_dir=extract_dir,
            img_out_dir=out_path / "images" / split_name,
            lbl_out_dir=out_path / "labels" / split_name,
        )
        split_sizes[split_name] = n_imgs
        for k, v in counts.items():
            total_counts[k] += v

    # Copy unseen held-out test photos into artifacts/samples for the live QA dashboard
    s_dir = Path(samples_dir)
    if not s_dir.is_absolute():
        s_dir = PROJECT_ROOT / s_dir
    s_dir.mkdir(parents=True, exist_ok=True)
    for old in s_dir.glob("real_pcb_*.jpg"):
        old.unlink()

    test_images = sorted((out_path / "images" / "test").glob("*.jpg"))
    copied_samples: list[str] = []
    for idx, src in enumerate(test_images[:num_demo_samples]):
        dst = s_dir / f"real_pcb_{idx + 1:02d}.jpg"
        shutil.copy2(src, dst)
        copied_samples.append(dst.name)

    data_yaml_path = out_path / "data.yaml"
    data_yaml = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(REAL_PCB_CLASSES),
        "names": {i: name for i, name in enumerate(REAL_PCB_CLASSES)},
    }
    with data_yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    summary = {
        "source": "huggingface:keremberke/pcb-defect-segmentation (CC BY 4.0)",
        "dataset_path": str(out_path.resolve()),
        "splits": split_sizes,
        "total_images": sum(split_sizes.values()),
        "class_distribution": total_counts,
        "demo_test_samples": copied_samples,
    }
    (out_path / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[RealData] Ready at {out_path} | Splits: {split_sizes}")
    print(f"[RealData] Total labeled defects: {total_counts}")
    print(f"[RealData] Copied {len(copied_samples)} unseen real test PCB photos to {s_dir}")
    return data_yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & prepare real PCB defect dataset (YOLO).")
    parser.add_argument("--output-dir", type=str, default="data/pcb_real")
    parser.add_argument("--samples-dir", type=str, default="artifacts/samples")
    parser.add_argument("--num-demo-samples", type=int, default=8)
    args = parser.parse_args()
    prepare_real_pcb_dataset(args.output_dir, args.samples_dir, args.num_demo_samples)


if __name__ == "__main__":
    main()
