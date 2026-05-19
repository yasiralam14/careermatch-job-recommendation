from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from careermatch.config import load_config, project_path
from careermatch.recommend import RecommendationService


def main() -> None:
    parser = argparse.ArgumentParser(description="Print example recommendations for one student.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--student-id", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)
    service = RecommendationService(project_path(config, "processed_dir"), project_path(config, "models_dir"))
    student_id = args.student_id or service.students[0]["student_id"]
    output = {"student_id": student_id, "recommendations": service.recommend(student_id, top_k=args.top_k)}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

