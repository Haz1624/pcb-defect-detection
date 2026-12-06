"""Build the cleaned & merged v5.0 Real PCB Defect Detection dataset for Colab / GPU training.

Combines three verified public, non-gated populated-PCB / solder-AOI datasets into our
unified 9-class industrial taxonomy while fixing major data-quality bottlenecks found
in v4.0:

1. ParsaVictor/pcb-solder-defect-detection (5,209 real PCB photos, 9 classes)
   - Automatically removes pitch-black empty fixture frames (mean luminance < 22 and 0 labels;
     v4.0 had ~1,197 such frames, including 63% of val and 62% of test).
   - Ensures every class with training data (including `oxidation`) has validation coverage.
2. keremberke/pcb-defect-segmentation (+189 real populated PCBs, CC BY 4.0)
   - Maps `dry_joint` -> `insufficient_solder`, `short_circuit` -> `solder_bridge`,
     `incorrect_installation` -> `shifted_component`, `pcb_damage` -> `physical_damage`.
3. KeenForgeAI/PCB_AoI_KubeEdge-corrected (+233 core industrial PCBA AOI tiles + optional
   882 leakage-free train-only augmented tiles = +1,115 images / 4,635 boxes)
   - Maps `Bad_podu` (insufficient solder paste) -> `insufficient_solder` and
     `Bad_qiaojiao` (solder bridge) -> `solder_bridge`.
4. Optional user custom YOLO dataset folder (e.g., real phone/camera PCB photos in Drive).

Also performs leak-free minority-class oversampling inside the `train` split ONLY
(`burn`, `shifted_component`, `solder_void`, `physical_damage`) so YOLO sees balanced
defect classes every epoch without contaminating `val` or `test`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import yaml

from vision_inspect.config import PROJECT_ROOT
from vision_inspect.data.prepare_large_solder_dataset import (
    LARGE_SOLDER_CLASSES,
    prepare_large_solder_dataset,
)
from vision_inspect.data.prepare_real_pcb_dataset import prepare_real_pcb_dataset

UNIFIED_CLASSES: list[str] = list(LARGE_SOLDER_CLASSES)
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(UNIFIED_CLASSES)}

# Verified semantic class mappings from auxiliary populated-PCB datasets into UNIFIED_CLASSES
KEREMBERKE_CLASS_MAP: dict[int, int] = {
    0: CLASS_TO_ID["insufficient_solder"],  # dry_joint
    1: CLASS_TO_ID["shifted_component"],  # incorrect_installation
    2: CLASS_TO_ID["physical_damage"],  # pcb_damage
    3: CLASS_TO_ID["solder_bridge"],  # short_circuit
}

KUBEEDGE_CLASS_MAP: dict[int, int] = {
    0: CLASS_TO_ID["insufficient_solder"],  # Bad_podu (insufficient solder paste)
    1: CLASS_TO_ID["solder_bridge"],  # Bad_qiaojiao (solder bridge)
}

# Train-only oversampling multipliers (1 = keep original only, 3 = original + 2 copies)
DEFAULT_OVERSAMPLE_FACTORS: dict[str, int] = {
    "burn": 3,
    "shifted_component": 2,
    "solder_void": 2,
    "physical_damage": 2,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_dark_empty_frame(image_path: Path, has_labels: bool, min_empty_luma: float = 24.0) -> bool:
    """Return True if an image is a pitch-black/corrupt empty fixture frame."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True
    mean_luma = float(img.mean())
    if not has_labels and mean_luma < min_empty_luma:
        return True
    # Drop completely dead/black frames even if labeled
    if mean_luma < 8.0:
        return True
    return False


def remap_yolo_label_lines(
    lines: list[str],
    class_map: dict[int, int] | None = None,
) -> list[str]:
    """Validate and optionally remap YOLO bounding-box lines."""
    remapped: list[str] = []
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue

        if class_map is not None:
            if cls_id not in class_map:
                continue
            cls_id = class_map[cls_id]
        elif cls_id < 0 or cls_id >= len(UNIFIED_CLASSES):
            continue

        if bw <= 0.001 or bh <= 0.001:
            continue
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        bw = max(0.001, min(1.0, bw))
        bh = max(0.001, min(1.0, bh))
        remapped.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return remapped


def _copy_yolo_split(
    src_img_dir: Path,
    src_lbl_dir: Path,
    dst_img_dir: Path,
    dst_lbl_dir: Path,
    prefix: str,
    class_map: dict[int, int] | None = None,
    filter_dark: bool = True,
    min_empty_luma: float = 24.0,
) -> dict[str, int]:
    """Copy a YOLO split into the unified dataset with optional dark-frame filtering."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {"kept": 0, "dropped_dark": 0, "boxes": 0}
    if not src_img_dir.exists():
        return stats

    for img_path in sorted(src_img_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        raw_lines = (
            lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if lbl_path.exists()
            else []
        )
        clean_lines = remap_yolo_label_lines(raw_lines, class_map=class_map)

        if filter_dark and is_dark_empty_frame(
            img_path, has_labels=bool(clean_lines), min_empty_luma=min_empty_luma
        ):
            stats["dropped_dark"] += 1
            continue

        out_stem = f"{prefix}__{img_path.stem}"
        dst_img = dst_img_dir / f"{out_stem}{img_path.suffix.lower()}"
        dst_lbl = dst_lbl_dir / f"{out_stem}.txt"
        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(clean_lines), encoding="utf-8")

        stats["kept"] += 1
        stats["boxes"] += len(clean_lines)

    return stats


def _download_kubeedge_aoi(cache_dir: Path, include_augmented: bool = True) -> Path | None:
    """Download KeenForgeAI/PCB_AoI_KubeEdge-corrected via huggingface_hub."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[v5Data] huggingface_hub not installed — skipping KubeEdge AOI dataset.")
        return None

    allow_patterns = ["images/**", "labels/**", "data.yaml"]
    if include_augmented:
        allow_patterns.extend(["augmented/images/**", "augmented/labels/**"])

    dest = cache_dir / "kubeedge_aoi"
    dest.mkdir(parents=True, exist_ok=True)
    print("[v5Data] Downloading KeenForgeAI/PCB_AoI_KubeEdge-corrected ...")
    snapshot_download(
        repo_id="KeenForgeAI/PCB_AoI_KubeEdge-corrected",
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=allow_patterns,
    )
    return dest


def _merge_custom_dataset(
    custom_dir: Path,
    out_root: Path,
) -> dict[str, int]:
    """Merge an optional user-supplied YOLO dataset (folder or .zip) into train/val."""
    totals = {"kept": 0, "dropped_dark": 0, "boxes": 0}
    if not custom_dir.exists():
        return totals

    work_roots: list[Path] = []
    for zf_path in sorted(custom_dir.glob("*.zip")):
        extract_dir = custom_dir / f"_extracted_{zf_path.stem}"
        if not extract_dir.exists():
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(extract_dir)
        work_roots.append(extract_dir)

    if (custom_dir / "images").exists() or (custom_dir / "train").exists():
        work_roots.append(custom_dir)

    for idx, root in enumerate(work_roots):
        prefix = f"custom{idx}"
        candidates = [
            ("train", root / "images" / "train", root / "labels" / "train"),
            ("val", root / "images" / "val", root / "labels" / "val"),
            ("val", root / "images" / "valid", root / "labels" / "valid"),
            ("train", root / "train" / "images", root / "train" / "labels"),
            ("val", root / "valid" / "images", root / "valid" / "labels"),
            ("val", root / "val" / "images", root / "val" / "labels"),
        ]
        for split, s_img, s_lbl in candidates:
            if s_img.exists():
                st = _copy_yolo_split(
                    s_img,
                    s_lbl,
                    out_root / "images" / split,
                    out_root / "labels" / split,
                    prefix=prefix,
                    class_map=None,
                    filter_dark=True,
                )
                for k in totals:
                    totals[k] += st[k]
    return totals


def _ensure_val_class_coverage(out_root: Path, class_name: str = "oxidation") -> int:
    """Move a small 10% slice of class-only train images to val if val has 0 instances."""
    cls_id = CLASS_TO_ID[class_name]
    val_lbl_dir = out_root / "labels" / "val"
    train_lbl_dir = out_root / "labels" / "train"
    train_img_dir = out_root / "images" / "train"
    val_img_dir = out_root / "images" / "val"

    # Check if val already contains this class
    for lp in val_lbl_dir.glob("*.txt"):
        for line in lp.read_text(encoding="utf-8").splitlines():
            if line.strip() and int(line.split()[0]) == cls_id:
                return 0

    candidates: list[Path] = []
    for lp in sorted(train_lbl_dir.glob("*.txt")):
        cls_ids = {int(x.split()[0]) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()}
        if cls_id in cls_ids:
            candidates.append(lp)

    if len(candidates) < 10:
        return 0

    move_n = max(1, int(len(candidates) * 0.10))
    step = max(1, len(candidates) // move_n)
    moved = 0
    for lp in candidates[::step][:move_n]:
        img_matches = [p for p in train_img_dir.glob(f"{lp.stem}.*") if p.suffix.lower() in IMAGE_EXTS]
        if not img_matches:
            continue
        shutil.move(str(img_matches[0]), str(val_img_dir / img_matches[0].name))
        shutil.move(str(lp), str(val_lbl_dir / lp.name))
        moved += 1
    return moved


def _oversample_rare_train_classes(
    out_root: Path,
    oversample_factors: dict[str, int],
) -> int:
    """Duplicate minority-class images inside `train` ONLY (zero val/test leakage)."""
    train_img_dir = out_root / "images" / "train"
    train_lbl_dir = out_root / "labels" / "train"
    factor_by_id = {CLASS_TO_ID[k]: v for k, v in oversample_factors.items() if k in CLASS_TO_ID and v > 1}
    if not factor_by_id:
        return 0

    added = 0
    orig_labels = sorted(train_lbl_dir.glob("*.txt"))
    for lp in orig_labels:
        lines = [x.strip() for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines:
            continue
        present_ids = {int(x.split()[0]) for x in lines}
        max_factor = max((factor_by_id.get(cid, 1) for cid in present_ids), default=1)
        if max_factor <= 1:
            continue

        img_matches = [p for p in train_img_dir.glob(f"{lp.stem}.*") if p.suffix.lower() in IMAGE_EXTS]
        if not img_matches:
            continue
        src_img = img_matches[0]

        for copy_idx in range(1, max_factor):
            dst_stem = f"{lp.stem}__os{copy_idx}"
            shutil.copy2(src_img, train_img_dir / f"{dst_stem}{src_img.suffix}")
            shutil.copy2(lp, train_lbl_dir / f"{dst_stem}.txt")
            added += 1

    return added


def _count_split_stats(out_root: Path) -> dict[str, dict]:
    report: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        img_dir = out_root / "images" / split
        lbl_dir = out_root / "labels" / split
        if not img_dir.exists():
            continue
        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        counts: Counter[str] = Counter()
        empty = 0
        for p in imgs:
            lp = lbl_dir / f"{p.stem}.txt"
            lines = [x.strip() for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()] if lp.exists() else []
            if not lines:
                empty += 1
            for x in lines:
                cid = int(x.split()[0])
                counts[UNIFIED_CLASSES[cid]] += 1
        report[split] = {
            "images": len(imgs),
            "background_clean_images": empty,
            "total_boxes": sum(counts.values()),
            "class_counts": {name: counts.get(name, 0) for name in UNIFIED_CLASSES},
        }
    return report


def prepare_v5_dataset(
    output_dir: str | Path = "data/pcb_v5_merged",
    cache_dir: str | Path = "data/_v5_sources",
    include_keremberke: bool = True,
    include_kubeedge: bool = True,
    include_kubeedge_aug: bool = True,
    oversample_rare: bool = True,
    custom_dir: str | Path | None = None,
    min_empty_luma: float = 24.0,
) -> Path:
    """Download, clean, merge, balance, and write `data.yaml` for v5.0 YOLO26s training."""
    out_root = Path(output_dir)
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    src_cache = Path(cache_dir)
    if not src_cache.is_absolute():
        src_cache = PROJECT_ROOT / src_cache
    src_cache.mkdir(parents=True, exist_ok=True)

    merge_log: dict[str, dict] = {}

    # 1. Core dataset: ParsaVictor/pcb-solder-defect-detection (5,209 real PCBs, 9 classes)
    large_yaml = prepare_large_solder_dataset(src_cache / "pcb_solder_large")
    large_root = large_yaml.parent
    pv_stats = {"kept": 0, "dropped_dark": 0, "boxes": 0}
    for split in ("train", "val", "test"):
        st = _copy_yolo_split(
            large_root / "images" / split,
            large_root / "labels" / split,
            out_root / "images" / split,
            out_root / "labels" / split,
            prefix="pv",
            class_map=None,
            filter_dark=True,
            min_empty_luma=min_empty_luma,
        )
        for k in pv_stats:
            pv_stats[k] += st[k]
    merge_log["ParsaVictor/pcb-solder-defect-detection"] = pv_stats
    print(f"[v5Data] Base ParsaVictor cleaned: {pv_stats}")

    # 2. Auxiliary dataset: keremberke/pcb-defect-segmentation (+189 real PCBs)
    if include_keremberke:
        kb_yaml = prepare_real_pcb_dataset(
            output_dir=src_cache / "pcb_real_keremberke",
            samples_dir=src_cache / "_tmp_samples",
            num_demo_samples=0,
        )
        kb_root = kb_yaml.parent
        kb_stats = {"kept": 0, "dropped_dark": 0, "boxes": 0}
        for split in ("train", "val", "test"):
            st = _copy_yolo_split(
                kb_root / "images" / split,
                kb_root / "labels" / split,
                out_root / "images" / split,
                out_root / "labels" / split,
                prefix="kb",
                class_map=KEREMBERKE_CLASS_MAP,
                filter_dark=True,
                min_empty_luma=min_empty_luma,
            )
            for k in kb_stats:
                kb_stats[k] += st[k]
        merge_log["keremberke/pcb-defect-segmentation"] = kb_stats
        print(f"[v5Data] Added keremberke real PCBs: {kb_stats}")

    # 3. Auxiliary dataset: KeenForgeAI/PCB_AoI_KubeEdge-corrected (+233 core + 882 train-only aug)
    if include_kubeedge:
        ke_root = _download_kubeedge_aoi(src_cache, include_augmented=include_kubeedge_aug)
        if ke_root is not None:
            ke_stats = {"kept": 0, "dropped_dark": 0, "boxes": 0}
            for split in ("train", "val", "test"):
                st = _copy_yolo_split(
                    ke_root / "images" / split,
                    ke_root / "labels" / split,
                    out_root / "images" / split,
                    out_root / "labels" / split,
                    prefix="ke",
                    class_map=KUBEEDGE_CLASS_MAP,
                    filter_dark=True,
                    min_empty_luma=min_empty_luma,
                )
                for k in ke_stats:
                    ke_stats[k] += st[k]
            if include_kubeedge_aug:
                # Train-only leakage-free augmentations (never added to val/test)
                aug_img_dir = ke_root / "augmented" / "images"
                aug_lbl_dir = ke_root / "augmented" / "labels"
                if (aug_img_dir / "train").exists():
                    aug_img_dir = aug_img_dir / "train"
                    aug_lbl_dir = aug_lbl_dir / "train"
                st = _copy_yolo_split(
                    aug_img_dir,
                    aug_lbl_dir,
                    out_root / "images" / "train",
                    out_root / "labels" / "train",
                    prefix="keaug",
                    class_map=KUBEEDGE_CLASS_MAP,
                    filter_dark=True,
                    min_empty_luma=min_empty_luma,
                )
                for k in ke_stats:
                    ke_stats[k] += st[k]
            merge_log["KeenForgeAI/PCB_AoI_KubeEdge-corrected"] = ke_stats
            print(f"[v5Data] Added KubeEdge industrial AOI: {ke_stats}")

    # 4. Optional user custom YOLO dataset (e.g. real phone camera captures)
    if custom_dir:
        c_path = Path(custom_dir)
        c_stats = _merge_custom_dataset(c_path, out_root)
        if c_stats["kept"] > 0:
            merge_log["custom_user_data"] = c_stats
            print(f"[v5Data] Added custom user data: {c_stats}")

    # 5. Ensure oxidation has validation split coverage so all 9 classes evaluate cleanly
    ox_moved = _ensure_val_class_coverage(out_root, "oxidation")
    if ox_moved:
        print(f"[v5Data] Stratified {ox_moved} oxidation images from train -> val for evaluation coverage.")

    # 6. Train-only minority class oversampling (burn, shifted_component, solder_void, physical_damage)
    oversampled_added = 0
    if oversample_rare:
        oversampled_added = _oversample_rare_train_classes(out_root, DEFAULT_OVERSAMPLE_FACTORS)
        print(f"[v5Data] Oversampled {oversampled_added} minority-class train images (zero val/test leakage).")

    data_yaml_path = out_root / "data.yaml"
    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(UNIFIED_CLASSES),
        "names": {i: name for i, name in enumerate(UNIFIED_CLASSES)},
    }
    with data_yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    split_report = _count_split_stats(out_root)
    summary = {
        "version": "v5.0-merged-clean",
        "data_yaml": str(data_yaml_path.resolve()),
        "sources": merge_log,
        "oxidation_val_stratified": ox_moved,
        "oversampled_train_copies": oversampled_added,
        "splits": split_report,
    }
    (out_root / "v5_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v5Data] v5.0 dataset ready at {data_yaml_path}")
    for sp, info in split_report.items():
        print(f"  {sp}: {info['images']} imgs | {info['total_boxes']} boxes | clean_bg={info['background_clean_images']}")
    return data_yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare cleaned & merged v5.0 PCB dataset for Colab/GPU training.")
    parser.add_argument("--output-dir", type=str, default="data/pcb_v5_merged")
    parser.add_argument("--cache-dir", type=str, default="data/_v5_sources")
    parser.add_argument("--no-keremberke", action="store_true")
    parser.add_argument("--no-kubeedge", action="store_true")
    parser.add_argument("--no-kubeedge-aug", action="store_true")
    parser.add_argument("--no-oversample", action="store_true")
    parser.add_argument("--custom-dir", type=str, default=None)
    args = parser.parse_args()

    prepare_v5_dataset(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        include_keremberke=not args.no_keremberke,
        include_kubeedge=not args.no_kubeedge,
        include_kubeedge_aug=not args.no_kubeedge_aug,
        oversample_rare=not args.no_oversample,
        custom_dir=args.custom_dir,
    )


if __name__ == "__main__":
    main()
