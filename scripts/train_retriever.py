from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from careermatch.config import ensure_dirs, load_config, project_path
from careermatch.io import read_jsonl
from careermatch.retriever import build_retriever
from careermatch.tracking import log_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/build the CareerMatch retrieval index.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_dirs(config)
    jobs = read_jsonl(project_path(config, "processed_dir") / "jobs.jsonl")
    metadata = build_retriever(
        jobs,
        project_path(config, "models_dir"),
        backend=config["embedding"]["backend"],
        dimension=int(config["embedding"]["dimension"]),
        model_name=config["embedding"].get("sentence_transformer_model", ""),
    )
    log_run(
        project_path(config, "artifacts_dir"),
        "train_retriever",
        {"num_jobs": len(jobs), "embedding_dimension": metadata["dimension"]},
        {"backend": metadata["backend"]},
        config.get("tracking", {}),
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
