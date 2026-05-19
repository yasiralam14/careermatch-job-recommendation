from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from careermatch.config import ensure_dirs, load_config, project_path
from careermatch.ingestion import load_jobs
from careermatch.io import write_jsonl
from careermatch.synthetic import generate_interactions, generate_students


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CareerMatch job, student, and interaction tables.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--num-students", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_dirs(config)
    sample_size = args.sample_size or int(config["sample_size"])
    num_students = args.num_students or int(config["num_students"])
    seed = int(config["random_seed"])
    processed_dir = project_path(config, "processed_dir")

    jobs = load_jobs(project_path(config, "raw_dir"), sample_size=sample_size, seed=seed)
    students = generate_students(jobs, num_students=num_students, seed=seed)
    interactions = generate_interactions(
        students,
        jobs,
        interactions_per_student=int(config["interactions_per_student"]),
        seed=seed,
    )

    write_jsonl(processed_dir / "jobs.jsonl", jobs)
    write_jsonl(processed_dir / "students.jsonl", students)
    write_jsonl(processed_dir / "interactions.jsonl", interactions)
    report = {
        "num_jobs": len(jobs),
        "num_students": len(students),
        "num_interactions": len(interactions),
        "jobs_with_skills": sum(1 for job in jobs if job.get("skills")),
        "sample_size": sample_size,
    }
    (processed_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

