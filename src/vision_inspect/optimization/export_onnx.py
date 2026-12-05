"""Export PyTorch YOLO weights to ONNX FP32 and Dynamic INT8 Quantized models."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import onnx

from vision_inspect.config import PROJECT_ROOT


def export_to_onnx(
    weights_path: str | Path = "artifacts/models/best.pt",
    output_dir: str | Path = "artifacts/models",
    imgsz: int = 640,
    opset: int = 17,
    quantize_int8: bool = True,
) -> dict[str, Any]:
    """Export trained PyTorch YOLO model to verified ONNX FP32 and INT8 variants."""
    from ultralytics import YOLO

    src_weights = Path(weights_path)
    if not src_weights.is_absolute():
        src_weights = PROJECT_ROOT / src_weights
    if not src_weights.exists():
        raise FileNotFoundError(
            f"Trained weights not found at {src_weights}. "
            "Run `python -m vision_inspect.training.train` first."
        )

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Export] Loading PyTorch model: {src_weights}")
    model = YOLO(str(src_weights))
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=True,
            dynamic=False,
        )
    )

    fp32_path = out_dir / "best_fp32.onnx"
    if exported_path.resolve() != fp32_path.resolve():
        shutil.copy2(exported_path, fp32_path)

    # Verify ONNX graph integrity
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    pt_size_mb = round(src_weights.stat().st_size / (1024 * 1024), 2)
    fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)

    report: dict[str, Any] = {
        "source_weights": str(src_weights),
        "pytorch_size_mb": pt_size_mb,
        "onnx_fp32_path": str(fp32_path),
        "onnx_fp32_size_mb": fp32_size_mb,
        "opset": opset,
        "imgsz": imgsz,
        "graph_verified": True,
    }

    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            int8_path = out_dir / "best_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
            reduction_pct = round((1.0 - int8_size_mb / max(fp32_size_mb, 1e-6)) * 100.0, 1)
            report.update(
                {
                    "onnx_int8_path": str(int8_path),
                    "onnx_int8_size_mb": int8_size_mb,
                    "int8_size_reduction_pct": reduction_pct,
                }
            )
            print(
                f"[Export] INT8 quantized model saved: {int8_path} "
                f"({int8_size_mb} MB, {reduction_pct}% smaller than FP32)"
            )
        except Exception as exc:  # pragma: no cover
            print(f"[Export] INT8 quantization skipped due to error: {exc}")
            report["onnx_int8_error"] = str(exc)

    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Export] Verified ONNX FP32 model saved: {fp32_path} ({fp32_size_mb} MB)")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained YOLO weights to ONNX FP32 and INT8.")
    parser.add_argument("--weights", type=str, default="artifacts/models/best.pt")
    parser.add_argument("--output-dir", type=str, default="artifacts/models")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-int8", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_to_onnx(
        weights_path=args.weights,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        opset=args.opset,
        quantize_int8=not args.no_int8,
    )


if __name__ == "__main__":
    main()
