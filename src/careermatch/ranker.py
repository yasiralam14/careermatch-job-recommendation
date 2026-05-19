from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .embeddings import sigmoid
from .features import FEATURE_NAMES


def train_logistic_ranker(
    x_rows: list[list[float]],
    y_rows: list[int],
    models_dir: Path,
    learning_rate: float = 0.08,
    epochs: int = 350,
    l2: float = 0.01,
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.float32)
    if x.size == 0:
        raise ValueError("No training rows were produced.")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    x_norm = (x - mean) / std
    weights = np.zeros(x_norm.shape[1], dtype=np.float32)
    bias = 0.0
    losses = []
    for _ in range(epochs):
        logits = x_norm @ weights + bias
        probs = 1.0 / (1.0 + np.exp(-logits))
        error = probs - y
        grad_w = (x_norm.T @ error) / len(y) + l2 * weights
        grad_b = float(error.mean())
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
        loss = float((-y * np.log(probs + 1e-8) - (1 - y) * np.log(1 - probs + 1e-8)).mean())
        losses.append(loss)
    np.savez(models_dir / "ranker.npz", weights=weights, bias=np.asarray([bias]), mean=mean, std=std)
    metadata = {
        "model_type": "numpy_logistic_ranker",
        "feature_names": FEATURE_NAMES,
        "final_loss": losses[-1],
        "epochs": epochs,
        "learning_rate": learning_rate,
        "l2": l2,
    }
    (models_dir / "ranker_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_ranker(models_dir: Path) -> dict:
    arrays = np.load(models_dir / "ranker.npz")
    metadata = json.loads((models_dir / "ranker_metadata.json").read_text(encoding="utf-8"))
    return {
        "weights": arrays["weights"],
        "bias": float(arrays["bias"][0]),
        "mean": arrays["mean"],
        "std": arrays["std"],
        "metadata": metadata,
    }


def score_features(model: dict, x_row: list[float]) -> float:
    x = (np.asarray(x_row, dtype=np.float32) - model["mean"]) / model["std"]
    logit = float(x @ model["weights"] + model["bias"])
    return sigmoid(logit)


def feature_contributions(model: dict, x_row: list[float]) -> dict[str, float]:
    x = (np.asarray(x_row, dtype=np.float32) - model["mean"]) / model["std"]
    values = x * model["weights"]
    return {name: float(value) for name, value in zip(model["metadata"]["feature_names"], values)}

