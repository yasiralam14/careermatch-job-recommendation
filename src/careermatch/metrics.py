from __future__ import annotations

import math


def recall_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    positives = {job_id for job_id, rel in relevant.items() if rel > 0}
    if not positives:
        return 0.0
    return len(set(ranked_ids[:k]) & positives) / len(positives)


def dcg_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    score = 0.0
    for idx, job_id in enumerate(ranked_ids[:k], start=1):
        rel = relevant.get(job_id, 0)
        score += (2**rel - 1) / math.log2(idx + 1)
    return score


def ndcg_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    ideal_ids = [job_id for job_id, _ in sorted(relevant.items(), key=lambda item: item[1], reverse=True)]
    ideal = dcg_at_k(ideal_ids, relevant, k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(ranked_ids, relevant, k) / ideal


def mrr_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    for idx, job_id in enumerate(ranked_ids[:k], start=1):
        if relevant.get(job_id, 0) > 0:
            return 1.0 / idx
    return 0.0


def map_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    positives = {job_id for job_id, rel in relevant.items() if rel > 0}
    if not positives:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for idx, job_id in enumerate(ranked_ids[:k], start=1):
        if job_id in positives:
            hits += 1
            precision_sum += hits / idx
    return precision_sum / min(len(positives), k)


def mean_metric(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0

