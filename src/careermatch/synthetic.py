from __future__ import annotations

import random
from collections import Counter
from datetime import datetime, timedelta

from .ingestion import stable_id
from .text import clean_text, tokenize


MAJORS = {
    "Computer Science": ["python", "java", "software", "api", "docker", "cloud", "kubernetes"],
    "Data Science": ["python", "sql", "machine learning", "statistics", "analytics", "nlp"],
    "Information Systems": ["sql", "tableau", "power bi", "dashboards", "etl", "business"],
    "Cybersecurity": ["security", "networking", "risk", "siem", "linux"],
    "Business Analytics": ["analytics", "excel", "product", "communication", "a/b testing"],
}


def _job_skill_tokens(job: dict) -> set[str]:
    return {skill.lower() for skill in job.get("skills", [])} | set(tokenize(job.get("title", "")))


def _choose_major(skills: list[str], title: str) -> str:
    haystack = " ".join([title, *skills]).lower()
    best_major = "Computer Science"
    best_score = -1
    for major, terms in MAJORS.items():
        score = sum(1 for term in terms if term in haystack)
        if score > best_score:
            best_major, best_score = major, score
    return best_major


def generate_students(jobs: list[dict], num_students: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    jobs_with_skills = [job for job in jobs if job.get("skills")] or jobs
    locations = [job.get("location", "") for job in jobs if job.get("location")]
    students: list[dict] = []
    for idx in range(num_students):
        anchor_jobs = rng.sample(jobs_with_skills, k=min(4, len(jobs_with_skills)))
        skill_counts: Counter[str] = Counter()
        title_terms: list[str] = []
        for job in anchor_jobs:
            skill_counts.update(skill.lower() for skill in job.get("skills", []))
            title_terms.extend(tokenize(job.get("title", "")))
        skills = [skill.title() for skill, _ in skill_counts.most_common(10)]
        major = _choose_major(skills, " ".join(title_terms))
        preferred_locations = rng.sample(locations, k=min(2, len(set(locations)))) if locations else ["Remote"]
        target_titles = [" ".join(title_terms[:3]).title() or anchor_jobs[0].get("title", "Analyst")]
        resume_text = clean_text(
            f"{major} student with experience in {', '.join(skills[:8])}. "
            f"Interested in {', '.join(target_titles)} roles."
        )
        students.append(
            {
                "student_id": f"stu_{idx:04d}",
                "major": major,
                "education_level": rng.choice(["bachelors", "masters"]),
                "skills": skills,
                "preferred_locations": preferred_locations,
                "preferred_industries": [],
                "target_titles": target_titles,
                "resume_text": resume_text,
                "profile_text": clean_text(f"{resume_text} Preferred locations: {', '.join(preferred_locations)}"),
            }
        )
    return students


def _compatibility(student: dict, job: dict) -> float:
    student_skills = {s.lower() for s in student.get("skills", [])}
    job_skills = {s.lower() for s in job.get("skills", [])}
    skill_overlap = len(student_skills & job_skills) / max(1, len(student_skills | job_skills))
    title_tokens = set(tokenize(" ".join(student.get("target_titles", []))))
    job_title_tokens = set(tokenize(job.get("title", "")))
    title_overlap = len(title_tokens & job_title_tokens) / max(1, len(title_tokens | job_title_tokens))
    location_match = float(job.get("location") in student.get("preferred_locations", []))
    return 0.64 * skill_overlap + 0.24 * title_overlap + 0.12 * location_match


def generate_interactions(
    students: list[dict],
    jobs: list[dict],
    interactions_per_student: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed + 17)
    base_time = datetime(2024, 1, 1, 9, 0, 0)
    rows: list[dict] = []
    for student in students:
        scored = []
        for job in jobs:
            score = _compatibility(student, job) + rng.uniform(-0.04, 0.04)
            scored.append((score, job))
        scored.sort(key=lambda item: item[0], reverse=True)
        positives = scored[: max(8, interactions_per_student // 3)]
        negatives = rng.sample(scored[len(positives) :], k=min(len(scored) - len(positives), interactions_per_student))
        selected = positives + negatives[: max(0, interactions_per_student - len(positives))]
        rng.shuffle(selected)
        for offset, (score, job) in enumerate(selected):
            if score >= 0.38:
                event_type, relevance = "apply", 3
            elif score >= 0.25:
                event_type, relevance = "save", 2
            elif score >= 0.14:
                event_type, relevance = "click", 1
            else:
                event_type, relevance = "ignore", 0
            rows.append(
                {
                    "interaction_id": stable_id(f"{student['student_id']}|{job['job_id']}|{offset}", "evt"),
                    "student_id": student["student_id"],
                    "job_id": job["job_id"],
                    "event_type": event_type,
                    "relevance": relevance,
                    "timestamp": (base_time + timedelta(minutes=len(rows))).isoformat(),
                    "split": "test" if offset % 5 == 0 else "train",
                }
            )
    return rows

