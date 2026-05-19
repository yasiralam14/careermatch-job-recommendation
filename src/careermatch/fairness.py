from __future__ import annotations

from collections import defaultdict


def exposure_by_group(
    students: list[dict],
    ranked_by_student: dict[str, list[str]],
    labels_by_student: dict[str, dict[str, int]] | None = None,
    k: int = 10,
) -> dict:
    students_by_id = {student["student_id"]: student for student in students}
    exposure: dict[str, list[float]] = defaultdict(list)
    relevance_weighted_exposure: dict[str, list[float]] = defaultdict(list)
    for student_id, ranked_ids in ranked_by_student.items():
        student = students_by_id.get(student_id)
        if not student:
            continue
        group = student.get("major", "unknown")
        value = 0.0
        relevant_value = 0.0
        labels = labels_by_student.get(student_id, {}) if labels_by_student else {}
        for rank, _ in enumerate(ranked_ids[:k], start=1):
            discount = 1.0 / rank
            value += discount
            relevant_value += discount * labels.get(ranked_ids[rank - 1], 0)
        exposure[group].append(value)
        relevance_weighted_exposure[group].append(relevant_value)
    averages = {
        group: sum(vals) / len(vals)
        for group, vals in relevance_weighted_exposure.items()
        if vals
    }
    if not averages:
        return {"group_exposure": {}, "max_min_ratio": 0.0, "note": "No exposure data available."}
    min_value = min(averages.values())
    max_value = max(averages.values())
    return {
        "relevance_weighted_exposure": averages,
        "raw_discounted_exposure": {
            group: sum(vals) / len(vals)
            for group, vals in exposure.items()
            if vals
        },
        "max_min_ratio": max_value / min_value if min_value > 0 else None,
        "note": "Audits exposure by synthetic major proxy groups. Sensitive attributes are not used as model features.",
    }
