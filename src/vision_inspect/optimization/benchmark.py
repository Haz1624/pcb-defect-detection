"""Hardware Performance Benchmark Suite: PyTorch vs ONNX Runtime (CPU & CUDA)."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil

from vision_inspect.config import PROJECT_ROOT
from vision_inspect.data.generate_pcb_dataset import generate_pcb_sample
from vision_inspect.inference.engine import preprocess_image


def _compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def benchmark_onnx_model(
    model_path: Path,
    provider: str,
    img_size: int = 640,
    warmup: int = 10,
    iterations: int = 50,
) -> dict[str, Any]:
    """Benchmark an ONNX model on a specific ONNX Runtime execution provider."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=[provider])
    active_providers = session.get_providers()
    if provider not in active_providers:
        raise RuntimeError(f"Requested provider {provider} not active (active: {active_providers})")

    input_name = session.get_inputs()[0].name
    sample_img, _ = generate_pcb_sample(img_size=img_size, seed=1234)
    tensor, _, _ = preprocess_image(sample_img, img_size)

    for _ in range(warmup):
        session.run(None, {input_name: tensor})

    latencies: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        session.run(None, {input_name: tensor})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    stats = _compute_latency_stats(latencies)
    return {
        "runtime": f"ONNX Runtime ({provider.replace('ExecutionProvider', '')})",
        "model_file": model_path.name,
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        **stats,
    }


def benchmark_pytorch_model(
    weights_path: Path,
    device: str,
    img_size: int = 640,
    warmup: int = 10,
    iterations: int = 50,
) -> dict[str, Any]:
    """Benchmark PyTorch / Ultralytics YOLO inference on CPU or CUDA."""
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    sample_img, _ = generate_pcb_sample(img_size=img_size, seed=1234)

    for _ in range(warmup):
        model.predict(sample_img, imgsz=img_size, device=device, verbose=False)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()

    latencies: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        model.predict(sample_img, imgsz=img_size, device=device, verbose=False)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    stats = _compute_latency_stats(latencies)
    label = "CUDA" if device != "cpu" else "CPU"
    return {
        "runtime": f"PyTorch Ultralytics ({label})",
        "model_file": weights_path.name,
        "model_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        **stats,
    }


def _collect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "onnxruntime_providers": ort.get_available_providers(),
        "gpu": "None",
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = f"{props.name} ({props.total_memory / (1024**3):.2f} GB VRAM)"
            info["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    return info


def run_benchmarks(
    models_dir: str | Path = "artifacts/models",
    output_dir: str | Path = "artifacts/benchmarks",
    img_size: int = 640,
    warmup: int = 10,
    iterations: int = 50,
) -> dict[str, Any]:
    """Run hardware benchmarks across all available exported artifacts."""
    m_dir = Path(models_dir)
    if not m_dir.is_absolute():
        m_dir = PROJECT_ROOT / m_dir
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    hw_info = _collect_hardware_info()
    results: list[dict[str, Any]] = []
    available_ort = ort.get_available_providers()

    pt_path = m_dir / "best.pt"
    fp32_path = m_dir / "best_fp32.onnx"
    int8_path = m_dir / "best_int8.onnx"

    if pt_path.exists():
        try:
            import torch

            if torch.cuda.is_available():
                print("[Benchmark] Running PyTorch CUDA...")
                results.append(benchmark_pytorch_model(pt_path, "0", img_size, warmup, iterations))
            print("[Benchmark] Running PyTorch CPU...")
            results.append(benchmark_pytorch_model(pt_path, "cpu", img_size, warmup, iterations))
        except Exception as exc:
            print(f"[Benchmark] PyTorch benchmark skipped: {exc}")

    if fp32_path.exists():
        if "CUDAExecutionProvider" in available_ort:
            try:
                print("[Benchmark] Running ONNX FP32 (CUDA)...")
                results.append(
                    benchmark_onnx_model(fp32_path, "CUDAExecutionProvider", img_size, warmup, iterations)
                )
            except Exception as exc:
                print(f"[Benchmark] ONNX CUDA benchmark skipped: {exc}")
        print("[Benchmark] Running ONNX FP32 (CPU)...")
        results.append(
            benchmark_onnx_model(fp32_path, "CPUExecutionProvider", img_size, warmup, iterations)
        )

    if int8_path.exists():
        print("[Benchmark] Running ONNX INT8 (CPU)...")
        results.append(
            benchmark_onnx_model(int8_path, "CPUExecutionProvider", img_size, warmup, iterations)
        )

    report = {
        "hardware": hw_info,
        "img_size": img_size,
        "iterations": iterations,
        "results": results,
    }

    json_path = out_dir / "benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Generate Markdown summary table for README / Model Card
    md_lines = [
        "# Hardware Inference Benchmark Report",
        "",
        f"- **OS:** {hw_info['os']}",
        f"- **CPU:** {hw_info['cpu']} ({hw_info['cpu_cores_logical']} logical cores)",
        f"- **RAM:** {hw_info['ram_gb']} GB",
        f"- **GPU:** {hw_info['gpu']}",
        f"- **Input Resolution:** {img_size}x{img_size} | **Iterations:** {iterations}",
        "",
        "| Runtime | Model | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (FPS) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['runtime']} | `{r['model_file']}` | {r['model_size_mb']} | "
            f"{r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | **{r['fps']}** |"
        )

    md_path = out_dir / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Benchmark] Saved JSON and Markdown reports to: {out_dir}")
    print("\n".join(md_lines))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime inference.")
    parser.add_argument("--models-dir", type=str, default="artifacts/models")
    parser.add_argument("--output-dir", type=str, default="artifacts/benchmarks")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_benchmarks(
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        img_size=args.imgsz,
        warmup=args.warmup,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    main()
