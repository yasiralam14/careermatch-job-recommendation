from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _write_warning(artifacts_dir: Path, backend: str, message: str) -> None:
    row = {
        "backend": backend,
        "timestamp": datetime.now(UTC).isoformat(),
        "message": message,
    }
    with (artifacts_dir / "tracking_warnings.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _flatten(prefix: str, value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        rows: dict[str, Any] = {}
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.update(_flatten(child_prefix, child))
        return rows
    if isinstance(value, (str, int, float, bool)) or value is None:
        return {prefix: value}
    return {prefix: json.dumps(value, sort_keys=True)}


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _log_mlflow(
    artifacts_dir: Path,
    run_name: str,
    metrics: dict[str, Any],
    params: dict[str, Any],
    tracking_config: dict[str, Any],
) -> None:
    if not tracking_config.get("mlflow", False):
        return
    try:
        import mlflow
    except ModuleNotFoundError:
        _write_warning(artifacts_dir, "mlflow", "mlflow is not installed; skipped MLflow logging.")
        return
    mlflow.set_experiment("careermatch")
    with mlflow.start_run(run_name=run_name):
        for key, value in _flatten("", params).items():
            mlflow.log_param(key, value)
        for key, value in _numeric_metrics(metrics).items():
            mlflow.log_metric(key, value)


def _log_wandb(
    artifacts_dir: Path,
    run_name: str,
    metrics: dict[str, Any],
    params: dict[str, Any],
    tracking_config: dict[str, Any],
) -> None:
    wandb_config = tracking_config.get("wandb", {})
    if not wandb_config.get("enabled", False):
        return
    try:
        import wandb
    except ModuleNotFoundError:
        _write_warning(artifacts_dir, "wandb", "wandb is not installed; skipped W&B logging.")
        return

    api_key = os.environ.get("WANDB_API_KEY")
    mode = os.environ.get("WANDB_MODE") or wandb_config.get("mode", "online")
    if mode != "offline" and not api_key:
        _write_warning(
            artifacts_dir,
            "wandb",
            "WANDB_API_KEY is not set; skipped online W&B logging. Set WANDB_MODE=offline to log locally.",
        )
        return

    project = os.environ.get("WANDB_PROJECT") or wandb_config.get("project", "careermatch")
    entity = os.environ.get("WANDB_ENTITY") or wandb_config.get("entity") or None
    tags = wandb_config.get("tags", [])
    try:
        if api_key:
            wandb.login(key=api_key, relogin=False)
        run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            job_type=run_name,
            config=_flatten("", params),
            tags=tags,
            mode=mode,
            reinit=True,
        )
        wandb.log(_numeric_metrics(metrics))
        if (artifacts_dir / "evaluation.json").exists():
            wandb.save(str(artifacts_dir / "evaluation.json"), policy="now")
        if (artifacts_dir / "model_card.md").exists():
            wandb.save(str(artifacts_dir / "model_card.md"), policy="now")
        run.finish()
    except Exception as exc:  # pragma: no cover - depends on local W&B/network setup.
        _write_warning(artifacts_dir, "wandb", f"W&B logging failed: {exc}")


def log_run(
    artifacts_dir: Path,
    run_name: str,
    metrics: dict,
    params: dict | None = None,
    tracking_config: dict | None = None,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    params = params or {}
    tracking_config = tracking_config or {}
    row = {
        "run_name": run_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "params": params,
    }
    if tracking_config.get("local", True):
        with (artifacts_dir / "runs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    _log_mlflow(artifacts_dir, run_name, metrics, params, tracking_config)
    _log_wandb(artifacts_dir, run_name, metrics, params, tracking_config)
