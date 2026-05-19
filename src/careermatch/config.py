from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "default.json"
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(PROJECT_ROOT)
    return config


def project_path(config: dict[str, Any], key: str) -> Path:
    raw_path = Path(config["paths"][key])
    return raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ("raw_dir", "processed_dir", "models_dir", "artifacts_dir"):
        project_path(config, key).mkdir(parents=True, exist_ok=True)

