from __future__ import annotations

import argparse
import json
from statistics import mean

import _bootstrap  # noqa: F401
from careermatch.config import ensure_dirs, load_config, project_path
from careermatch.fairness import exposure_by_group
from careermatch.features import build_behavior_profiles, feature_vector, relevance_lookup
from careermatch.io import read_jsonl
from careermatch.metrics import map_at_k, mean_metric, mrr_at_k, ndcg_at_k, recall_at_k
from careermatch.ranker import load_ranker, score_features
from careermatch.retriever import load_retriever, retrieve_for_student
from careermatch.tracking import log_run


def evaluate(config: dict) -> dict:
    processed_dir = project_path(config, "processed_dir")
    models_dir = project_path(config, "models_dir")
    artifacts_dir = project_path(config, "artifacts_dir")
    jobs = read_jsonl(processed_dir / "jobs.jsonl")
    students = read_jsonl(processed_dir / "students.jsonl")
    interactions = read_jsonl(processed_dir / "interactions.jsonl")
    jobs_by_id = {job["job_id"]: job for job in jobs}
    labels = relevance_lookup(interactions, split="test")
    behavior = build_behavior_profiles(students, jobs_by_id, interactions)
    matrix, job_ids, retriever_metadata = load_retriever(models_dir)
    ranker = load_ranker(models_dir)

    retrieval_k = int(config["retrieval_top_k"])
    ranking_k = int(config["ranking_top_k"])
    retrieval_recalls = []
    cosine_ndcgs = []
    ranker_ndcgs = []
    ranker_maps = []
    ranker_mrrs = []
    ranked_by_student: dict[str, list[str]] = {}

    for student in students:
        relevant = labels.get(student["student_id"], {})
        if not any(rel > 0 for rel in relevant.values()):
            continue
        candidates = retrieve_for_student(student, matrix, job_ids, retriever_metadata, retrieval_k)
        retrieved_ids = [row["job_id"] for row in candidates]
        retrieval_recalls.append(recall_at_k(retrieved_ids, relevant, retrieval_k))
        cosine_ndcgs.append(ndcg_at_k(retrieved_ids, relevant, ranking_k))

        reranked = []
        for candidate in candidates:
            job = jobs_by_id[candidate["job_id"]]
            x_row = feature_vector(
                student,
                job,
                behavior.get(student["student_id"]),
                retrieval_score=candidate["retrieval_score"],
            )
            reranked.append((candidate["job_id"], score_features(ranker, x_row)))
        reranked.sort(key=lambda item: item[1], reverse=True)
        ranked_ids = [job_id for job_id, _ in reranked]
        ranked_by_student[student["student_id"]] = ranked_ids
        ranker_ndcgs.append(ndcg_at_k(ranked_ids, relevant, ranking_k))
        ranker_maps.append(map_at_k(ranked_ids, relevant, ranking_k))
        ranker_mrrs.append(mrr_at_k(ranked_ids, relevant, ranking_k))

    metrics = {
        f"retrieval_recall@{retrieval_k}": mean_metric(retrieval_recalls),
        f"cosine_ndcg@{ranking_k}": mean_metric(cosine_ndcgs),
        f"ranker_ndcg@{ranking_k}": mean_metric(ranker_ndcgs),
        f"ranker_map@{ranking_k}": mean_metric(ranker_maps),
        f"ranker_mrr@{ranking_k}": mean_metric(ranker_mrrs),
        "evaluated_students": len(ranker_ndcgs),
        "avg_candidates_per_student": retrieval_k if students else 0,
    }
    result = {
        "metrics": metrics,
        "fairness": exposure_by_group(students, ranked_by_student, labels, k=min(10, ranking_k)),
        "baseline": "Pure embedding cosine similarity over hashed profile/job text.",
        "model": "Embedding retrieval followed by NumPy logistic ranker over matching features.",
    }
    (artifacts_dir / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log_run(
        artifacts_dir,
        "evaluate",
        metrics,
        {"retrieval_top_k": retrieval_k, "ranking_top_k": ranking_k},
        config.get("tracking", {}),
    )
    return result


def write_model_card(config: dict, evaluation: dict) -> None:
    artifacts_dir = project_path(config, "artifacts_dir")
    metrics = evaluation["metrics"]
    fairness = evaluation["fairness"]
    text = f"""# CareerMatch Model Card

## Intended Use

CareerMatch is a portfolio demonstration of personalized job recommendation for students and early-career candidates. It ranks jobs from a sampled LinkedIn-style catalog using profile text, skills, location preferences, and synthetic behavior data.

## Data

The job catalog is sampled from local raw CSV files when available. Because this dataset does not include full job descriptions, job text is composed from title, company, location, job type/level, and skill fields. Student profiles and interactions are synthetic and generated from the observed job skill distribution.

## Model

Stage 1 retrieves candidates with embedding similarity. The default local backend uses deterministic hashed text embeddings so the project runs without external APIs. Stage 2 applies a learned NumPy logistic ranker using skill overlap, title similarity, location match, seniority match, education match, behavior affinity, and retrieval score.

## Evaluation

Metrics from the latest run:

```json
{json.dumps(metrics, indent=2)}
```

## Fairness and Responsible AI

Sensitive attributes are not used as ranking features. The current audit reports exposure across synthetic major proxy groups, which is useful for debugging but not a substitute for a real protected-class fairness audit.

```json
{json.dumps(fairness, indent=2)}
```

## Limitations

- Performance numbers are demonstration metrics over synthetic interactions.
- Missing full job descriptions limits semantic matching quality.
- The fairness audit uses synthetic proxy groups and should not be treated as a production compliance assessment.
- Online A/B testing, human review, and bias assessment would be required before real deployment.
"""
    (artifacts_dir / "model_card.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval, ranking, and exposure metrics.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_dirs(config)
    result = evaluate(config)
    write_model_card(config, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
