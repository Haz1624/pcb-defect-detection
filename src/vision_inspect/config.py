"""Typed configuration loader for training and inference serving."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_project_root() -> Path:
    """Resolve repository/app root reliably for both editable installs and Docker wheels."""
    env_root = os.getenv("VISION_INSPECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "configs").exists():
        return source_root
    cwd = Path.cwd()
    if (cwd / "configs").exists() or (cwd / "artifacts").exists():
        return cwd
    return source_root


PROJECT_ROOT = _resolve_project_root()

DEFAULT_CLASSES: list[str] = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short_circuit",
    "spurious_copper",
    "missing_component",
]


class ServingSettings(BaseSettings):
    """Runtime settings for the FastAPI inference service."""

    model_config = SettingsConfigDict(
        env_prefix="VISION_INSPECT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_path: str = Field(default="artifacts/models/best_fp32.onnx")
    model_version: str = Field(default="1.0.0")
    device: str = Field(default="auto")
    img_size: int = Field(default=640, ge=128, le=1280)
    conf_threshold: float = Field(default=0.35, ge=0.01, le=0.99)
    iou_threshold: float = Field(default=0.45, ge=0.05, le=0.95)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    max_batch_size: int = Field(default=16, ge=1, le=64)
    warmup_runs: int = Field(default=3, ge=0, le=20)
    max_allowed_defects: int = Field(default=0, ge=0)
    classes: list[str] = Field(default_factory=lambda: list(DEFAULT_CLASSES))
    critical_classes: list[str] = Field(
        default_factory=lambda: ["open_circuit", "short_circuit", "missing_component"]
    )


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def load_serving_settings(yaml_path: str | Path | None = None) -> ServingSettings:
    """Load serving settings from YAML and override with environment variables."""
    overrides: dict[str, Any] = {}
    cfg_file = Path(yaml_path) if yaml_path else PROJECT_ROOT / "configs" / "serving.yaml"
    if cfg_file.exists():
        raw = load_yaml_config(cfg_file)
        model_cfg = raw.get("model", {})
        qa_cfg = raw.get("qa_policy", {})
        server_cfg = raw.get("server", {})
        overrides = {
            "model_path": model_cfg.get("path", "artifacts/models/best_fp32.onnx"),
            "model_version": model_cfg.get("version", "1.0.0"),
            "img_size": model_cfg.get("input_size", 640),
            "conf_threshold": model_cfg.get("conf_threshold", 0.35),
            "iou_threshold": model_cfg.get("iou_threshold", 0.45),
            "device": model_cfg.get("device", "auto"),
            "classes": model_cfg.get("classes", list(DEFAULT_CLASSES)),
            "max_allowed_defects": qa_cfg.get("max_allowed_defects", 0),
            "critical_classes": qa_cfg.get(
                "critical_classes",
                ["open_circuit", "short_circuit", "missing_component"],
            ),
            "host": server_cfg.get("host", "0.0.0.0"),
            "port": server_cfg.get("port", 8000),
            "max_batch_size": server_cfg.get("max_batch_size", 16),
            "warmup_runs": server_cfg.get("warmup_runs", 3),
        }

    # Environment variables take precedence over YAML defaults
    env_settings = ServingSettings()
    merged = {**overrides, **env_settings.model_dump(exclude_unset=True)}
    return ServingSettings(**merged)
