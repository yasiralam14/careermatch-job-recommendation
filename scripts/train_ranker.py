from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from careermatch.config import ensure_dirs, load_config, project_path
from careermatch.features import build_behavior_profiles, build_training_rows
from careermatch.io import read_jsonl
from careermatch.ranker import train_logistic_ranker
from careermatch.tracking import log_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CareerMatch learned ranker.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_dirs(config)
    processed_dir = project_path(config, "processed_dir")
    jobs = read_jsonl(processed_dir / "jobs.jsonl")
    students = read_jsonl(processed_dir / "students.jsonl")
    interactions = read_jsonl(processed_dir / "interactions.jsonl")
    jobs_by_id = {job["job_id"]: job for job in jobs}
    behavior = build_behavior_profiles(students, jobs_by_id, interactions)
    x_rows, y_rows, relevance = build_training_rows(students, jobs, interactions, behavior)
    metadata = train_logistic_ranker(
        x_rows,
        y_rows,
        project_path(config, "models_dir"),
        learning_rate=float(config["ranker"]["learning_rate"]),
        epochs=int(config["ranker"]["epochs"]),
        l2=float(config["ranker"]["l2"]),
    )
    metrics = {
        "num_training_rows": len(x_rows),
        "positive_rate": sum(y_rows) / len(y_rows) if y_rows else 0.0,
        "final_loss": metadata["final_loss"],
        "mean_relevance": sum(relevance) / len(relevance) if relevance else 0.0,
    }
    log_run(
        project_path(config, "artifacts_dir"),
        "train_ranker",
        metrics,
        config["ranker"],
        config.get("tracking", {}),
    )
    print(json.dumps({"metadata": metadata, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
