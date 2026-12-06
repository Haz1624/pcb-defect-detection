"""PyTorch / Ultralytics YOLO Training Pipeline with MLflow Experiment Tracking."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from vision_inspect.config import PROJECT_ROOT, load_yaml_config


def resolve_device(requested: str) -> str:
    """Resolve training device ('auto' -> CUDA GPU 0 if available else 'cpu')."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[Train] CUDA GPU detected: {gpu_name} ({vram_gb:.2f} GB VRAM)")
            return "0"
    except Exception as exc:  # pragma: no cover
        print(f"[Train] CUDA detection warning: {exc}")
    print("[Train] CUDA not available; falling back to CPU.")
    return "cpu"


def train_model(
    config_path: str | Path = "configs/training.yaml",
    data_yaml: str | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    imgsz: int | None = None,
    architecture: str | None = None,
    device: str | None = None,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Train a YOLO defect detector, track metrics in MLflow, and save best weights."""
    from ultralytics import YOLO

    cfg = load_yaml_config(config_path)
    proj_cfg = cfg.get("project", {})
    ds_cfg = cfg.get("dataset", {})
    model_cfg = cfg.get("model", {})
    out_cfg = cfg.get("output", {})

    resolved_data = Path(data_yaml or ds_cfg.get("data_yaml", "data/pcb_synthetic/data.yaml"))
    if not resolved_data.is_absolute():
        resolved_data = PROJECT_ROOT / resolved_data
    if not resolved_data.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found at {resolved_data}. "
            "Run `python -m vision_inspect.data.generate_pcb_dataset` first or pass --data."
        )

    run_epochs = epochs or int(model_cfg.get("epochs", 25))
    run_batch = batch or int(model_cfg.get("batch", 8))
    run_imgsz = imgsz or int(model_cfg.get("imgsz", 640))
    run_arch = architecture or str(model_cfg.get("architecture", "yolo11n.pt"))
    run_device = resolve_device(device or str(model_cfg.get("device", "auto")))
    run_workers = int(model_cfg.get("workers", 2))
    run_seed = int(proj_cfg.get("seed", 42))

    runs_dir = PROJECT_ROOT / out_cfg.get("runs_dir", "runs/train")
    models_dir = PROJECT_ROOT / out_cfg.get("exported_models_dir", "artifacts/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    mlflow_mod = None
    if enable_mlflow:
        try:
            import mlflow

            mlflow_mod = mlflow
            db_path = (PROJECT_ROOT / "mlflow.db").resolve().as_posix()
            mlflow.set_tracking_uri(f"sqlite:///{db_path}")
            mlflow.set_experiment(proj_cfg.get("experiment_name", "pcb-defect-detection"))
        except Exception as exc:  # pragma: no cover
            print(f"[Train] MLflow disabled due to error: {exc}")
            mlflow_mod = None

    start_time = time.perf_counter()
    model = YOLO(run_arch)
    results = model.train(
        data=str(resolved_data),
        epochs=run_epochs,
        imgsz=run_imgsz,
        batch=run_batch,
        device=run_device,
        workers=run_workers,
        optimizer=model_cfg.get("optimizer", "AdamW"),
        lr0=float(model_cfg.get("lr0", 0.002)),
        patience=int(model_cfg.get("patience", 10)),
        amp=bool(model_cfg.get("amp", True)) if run_device != "cpu" else False,
        seed=run_seed,
        project=str(runs_dir),
        name=proj_cfg.get("name", "vision-inspect-pcb"),
        exist_ok=True,
        verbose=True,
    )
    elapsed_sec = time.perf_counter() - start_time

    save_dir = Path(results.save_dir)
    best_weights_src = save_dir / "weights" / "best.pt"
    if not best_weights_src.exists():
        best_weights_src = save_dir / "weights" / "last.pt"

    best_weights_dst = models_dir / "best.pt"
    shutil.copy2(best_weights_src, best_weights_dst)

    # Extract standard evaluation metrics from Ultralytics results
    metrics_dict: dict[str, float] = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        for k, v in results.results_dict.items():
            clean_key = k.replace("metrics/", "").replace("(B)", "").strip()
            try:
                metrics_dict[clean_key] = round(float(v), 5)
            except (TypeError, ValueError):
                pass

    report: dict[str, Any] = {
        "architecture": run_arch,
        "device": run_device,
        "epochs": run_epochs,
        "batch_size": run_batch,
        "img_size": run_imgsz,
        "training_time_sec": round(elapsed_sec, 2),
        "best_weights": str(best_weights_dst),
        "metrics": metrics_dict,
    }

    report_path = models_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if mlflow_mod is not None:
        with mlflow_mod.start_run(run_name=f"{Path(run_arch).stem}-e{run_epochs}-b{run_batch}"):
            mlflow_mod.log_params(
                {
                    "architecture": run_arch,
                    "device": run_device,
                    "epochs": run_epochs,
                    "batch_size": run_batch,
                    "img_size": run_imgsz,
                    "optimizer": model_cfg.get("optimizer", "AdamW"),
                    "seed": run_seed,
                }
            )
            mlflow_mod.log_metrics(
                {
                    **{k.replace("-", "_"): v for k, v in metrics_dict.items()},
                    "training_time_sec": round(elapsed_sec, 2),
                }
            )
            mlflow_mod.log_artifact(str(report_path))
            mlflow_mod.log_artifact(str(best_weights_dst))

    print(f"[Train] Completed in {elapsed_sec:.1f}s. Best weights saved to: {best_weights_dst}")
    print(f"[Train] Validation metrics: {metrics_dict}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO defect detection model with MLflow tracking.")
    parser.add_argument("--config", type=str, default="configs/training.yaml")
    parser.add_argument("--data", type=str, default=None, help="Path to YOLO data.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--model", type=str, default=None, help="Base YOLO checkpoint (e.g., yolo11n.pt)")
    parser.add_argument("--device", type=str, default=None, help="'auto', '0', or 'cpu'")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        config_path=args.config,
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        architecture=args.model,
        device=args.device,
        enable_mlflow=not args.no_mlflow,
    )


if __name__ == "__main__":
    main()
