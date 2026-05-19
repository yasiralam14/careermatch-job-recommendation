from __future__ import annotations

from .features import FEATURE_NAMES


def explain_recommendation(student: dict, job: dict, features: list[float], contributions: dict[str, float]) -> list[str]:
    feature_map = dict(zip(FEATURE_NAMES, features))
    explanations: list[str] = []
    overlap_count = int(feature_map.get("skill_overlap_count", 0))
    if overlap_count:
        explanations.append(f"Matched {overlap_count} of your listed skills")
    if feature_map.get("location_match", 0) > 0:
        explanations.append(f"Matches your preferred location: {job.get('location')}")
    if feature_map.get("behavior_skill_affinity", 0) >= 0.3:
        explanations.append("Similar to roles you clicked, saved, or applied to")
    if feature_map.get("title_similarity", 0) > 0:
        explanations.append(f"Similar title to your target roles: {job.get('title')}")
    positive = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    if positive and positive[0][1] > 0:
        explanations.append(f"Top ranker signal: {positive[0][0].replace('_', ' ')}")
    if not explanations:
        explanations.append("Recommended from overall profile and embedding similarity")
    return explanations[:4]

