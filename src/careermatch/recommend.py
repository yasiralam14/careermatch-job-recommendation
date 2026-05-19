from __future__ import annotations

from pathlib import Path

from .explain import explain_recommendation
from .features import build_behavior_profiles, feature_vector
from .io import read_jsonl
from .ranker import feature_contributions, load_ranker, score_features
from .retriever import load_retriever, retrieve_for_student


class RecommendationService:
    def __init__(self, processed_dir: Path, models_dir: Path):
        self.processed_dir = processed_dir
        self.models_dir = models_dir
        self.jobs = read_jsonl(processed_dir / "jobs.jsonl")
        self.students = read_jsonl(processed_dir / "students.jsonl")
        self.interactions = read_jsonl(processed_dir / "interactions.jsonl")
        self.jobs_by_id = {job["job_id"]: job for job in self.jobs}
        self.students_by_id = {student["student_id"]: student for student in self.students}
        self.behavior_profiles = build_behavior_profiles(self.students, self.jobs_by_id, self.interactions)
        self.matrix, self.job_ids, self.retriever_metadata = load_retriever(models_dir)
        self.ranker = load_ranker(models_dir)

    def recommend(self, student_id: str, top_k: int = 10, candidate_k: int = 100) -> list[dict]:
        student = self.students_by_id.get(student_id)
        if student is None:
            raise KeyError(f"Unknown student_id: {student_id}")
        candidates = retrieve_for_student(student, self.matrix, self.job_ids, self.retriever_metadata, candidate_k)
        ranked = []
        for candidate in candidates:
            job = self.jobs_by_id[candidate["job_id"]]
            x_row = feature_vector(
                student,
                job,
                self.behavior_profiles.get(student_id),
                retrieval_score=candidate["retrieval_score"],
            )
            score = score_features(self.ranker, x_row)
            contributions = feature_contributions(self.ranker, x_row)
            ranked.append(
                {
                    "job_id": job["job_id"],
                    "title": job.get("title"),
                    "company": job.get("company"),
                    "location": job.get("location"),
                    "score": score,
                    "retrieval_score": candidate["retrieval_score"],
                    "explanations": explain_recommendation(student, job, x_row, contributions),
                }
            )
        ranked.sort(key=lambda row: row["score"], reverse=True)
        return ranked[:top_k]

