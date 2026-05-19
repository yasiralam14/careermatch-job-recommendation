from __future__ import annotations

from collections import defaultdict

from .text import infer_education, jaccard_text


FEATURE_NAMES = [
    "skill_overlap_count",
    "skill_jaccard",
    "title_similarity",
    "location_match",
    "seniority_match",
    "education_match",
    "behavior_skill_affinity",
    "retrieval_score",
]


def build_behavior_profiles(students: list[dict], jobs_by_id: dict[str, dict], interactions: list[dict]) -> dict[str, set[str]]:
    profiles: dict[str, set[str]] = {student["student_id"]: set() for student in students}
    for row in interactions:
        if row.get("split") != "train" or int(row.get("relevance", 0)) <= 0:
            continue
        job = jobs_by_id.get(row["job_id"])
        if not job:
            continue
        profiles[row["student_id"]].update(skill.lower() for skill in job.get("skills", []))
    return profiles


def feature_vector(student: dict, job: dict, behavior_skills: set[str] | None = None, retrieval_score: float = 0.0) -> list[float]:
    student_skills = {skill.lower() for skill in student.get("skills", [])}
    job_skills = {skill.lower() for skill in job.get("skills", [])}
    union = student_skills | job_skills
    skill_overlap = student_skills & job_skills
    behavior_skills = behavior_skills or set()
    job_seniority = job.get("seniority") or job.get("job_level", "").lower()
    target_seniority = "intern" if "intern" in " ".join(student.get("target_titles", [])).lower() else "mid"
    required_education = job.get("required_education") or infer_education(job.get("skills", []), job.get("title", ""))
    education_match = required_education in ("unspecified", student.get("education_level"))
    behavior_affinity = len(behavior_skills & job_skills) / max(1, len(job_skills))
    return [
        float(len(skill_overlap)),
        float(len(skill_overlap) / max(1, len(union))),
        float(jaccard_text(" ".join(student.get("target_titles", [])), job.get("title", ""))),
        float(job.get("location") in student.get("preferred_locations", [])),
        float(job_seniority == target_seniority),
        float(education_match),
        float(behavior_affinity),
        float(retrieval_score),
    ]


def build_training_rows(
    students: list[dict],
    jobs: list[dict],
    interactions: list[dict],
    behavior_profiles: dict[str, set[str]],
) -> tuple[list[list[float]], list[int], list[int]]:
    students_by_id = {student["student_id"]: student for student in students}
    jobs_by_id = {job["job_id"]: job for job in jobs}
    x_rows: list[list[float]] = []
    y_rows: list[int] = []
    relevance: list[int] = []
    for row in interactions:
        if row.get("split") != "train":
            continue
        student = students_by_id.get(row["student_id"])
        job = jobs_by_id.get(row["job_id"])
        if not student or not job:
            continue
        x_rows.append(feature_vector(student, job, behavior_profiles.get(student["student_id"])))
        rel = int(row.get("relevance", 0))
        y_rows.append(1 if rel > 0 else 0)
        relevance.append(rel)
    return x_rows, y_rows, relevance


def relevance_lookup(interactions: list[dict], split: str = "test") -> dict[str, dict[str, int]]:
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in interactions:
        if row.get("split") == split:
            labels[row["student_id"]][row["job_id"]] = int(row.get("relevance", 0))
    return labels

