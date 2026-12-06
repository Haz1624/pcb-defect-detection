"""Download and prepare the large real-world PCB Solder & Assembly Defect dataset.

Source: https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection
- 5,209 real PCB photographs (3,836 train / 687 val / 686 test)
- 14,101 labeled defect instances across 9 industrial solder & assembly classes:
  0: insufficient_solder
  1: excess_solder
  2: solder_bridge
  3: solder_void
  4: missing_component
  5: shifted_component
  6: burn
  7: physical_damage
  8: oxidation
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

import yaml

from vision_inspect.config import PROJECT_ROOT

DATASET_ZIP_URL = (
    "https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection"
    "/resolve/main/images_and_labels.zip"
)

LARGE_SOLDER_CLASSES = [
    "insufficient_solder",
    "excess_solder",
    "solder_bridge",
    "solder_void",
    "missing_component",
    "shifted_component",
    "burn",
    "physical_damage",
    "oxidation",
]


def download_with_progress(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 350_000_000:
        print(f"[LargeData] Using cached archive: {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return

    print(f"[LargeData] Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "VisionInspectAI/2.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)  # 1 MB chunks
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 10:
                    print(
                        f"[LargeData] Progress: {pct}% "
                        f"({downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB)",
                        flush=True,
                    )
                    last_pct = pct
    print(f"[LargeData] Download complete: {dest.stat().st_size / (1024**2):.1f} MB")


def prepare_large_solder_dataset(output_dir: str | Path = "data/pcb_solder_large") -> Path:
    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    zip_path = out_path / "images_and_labels.zip"
    download_with_progress(DATASET_ZIP_URL, zip_path)

    train_dir = out_path / "images" / "train"
    if not train_dir.exists() or not any(train_dir.iterdir()):
        print(f"[LargeData] Extracting {zip_path.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_path)
        print("[LargeData] Extraction complete.")

    # Locate the directory containing images/train (handles optional top-level folder in zip)
    root_dir = out_path
    if not (root_dir / "images" / "train").exists():
        matches = list(out_path.rglob("images/train"))
        if not matches:
            raise FileNotFoundError(f"Could not locate images/train after extracting {zip_path}")
        root_dir = matches[0].parent.parent

    splits: dict[str, int] = {}
    for split in ("train", "val", "test"):
        img_dir = root_dir / "images" / split
        if img_dir.exists():
            splits[split] = sum(
                1 for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
        else:
            splits[split] = 0

    data_yaml_path = root_dir / "data.yaml"
    data_yaml = {
        "path": str(root_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(LARGE_SOLDER_CLASSES),
        "names": {i: name for i, name in enumerate(LARGE_SOLDER_CLASSES)},
    }
    with data_yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    summary = {
        "source": "huggingface:ParsaVictor/pcb-solder-defect-detection",
        "dataset_root": str(root_dir.resolve()),
        "data_yaml": str(data_yaml_path.resolve()),
        "splits": splits,
        "total_images": sum(splits.values()),
        "classes": LARGE_SOLDER_CLASSES,
    }
    (out_path / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[LargeData] Ready: {summary['total_images']} images | Splits: {splits}")
    print(f"[LargeData] data.yaml: {data_yaml_path}")
    return data_yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & prepare large real PCB solder dataset.")
    parser.add_argument("--output-dir", type=str, default="data/pcb_solder_large")
    args = parser.parse_args()
    prepare_large_solder_dataset(args.output_dir)


if __name__ == "__main__":
    main()
