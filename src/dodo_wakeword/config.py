"""Validated project configuration."""
from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a mapping")
    required = ("project", "audio", "data", "training", "evaluation", "paths")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")
    if not cfg["project"].get("target_phrases"):
        raise ValueError("At least one target phrase is required")
    if cfg["audio"].get("sample_rate") != 16000:
        raise ValueError("openWakeWord requires 16000 Hz training/inference audio")
    if cfg["training"].get("steps", 0) <= 0:
        raise ValueError("training.steps must be positive")
    if cfg["training"].get("device") not in {"gpu", "cpu", "auto"}:
        raise ValueError("training.device must be gpu, cpu, or auto")
    return cfg
