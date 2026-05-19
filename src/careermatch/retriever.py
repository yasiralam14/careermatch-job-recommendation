from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .embeddings import cosine_top_k, encode_texts


def build_retriever(
    jobs: list[dict],
    models_dir: Path,
    backend: str = "hashing",
    dimension: int = 384,
    model_name: str = "",
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    texts = [job.get("text", "") for job in jobs]
    effective_model_name = model_name if backend == "sentence-transformers" else ""
    embeddings = encode_texts(texts, backend=backend, dimension=dimension, model_name=model_name)
    np.save(models_dir / "job_embeddings.npy", embeddings)
    job_ids = [job["job_id"] for job in jobs]
    (models_dir / "job_ids.json").write_text(json.dumps(job_ids, indent=2), encoding="utf-8")
    metadata = {"backend": backend, "dimension": int(embeddings.shape[1]), "model_name": effective_model_name}
    (models_dir / "retriever_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_retriever(models_dir: Path) -> tuple[np.ndarray, list[str], dict]:
    matrix = np.load(models_dir / "job_embeddings.npy")
    job_ids = json.loads((models_dir / "job_ids.json").read_text(encoding="utf-8"))
    metadata = json.loads((models_dir / "retriever_metadata.json").read_text(encoding="utf-8"))
    return matrix, job_ids, metadata


def retrieve_for_student(student: dict, matrix: np.ndarray, job_ids: list[str], metadata: dict, top_k: int) -> list[dict]:
    query = encode_texts(
        [student.get("profile_text") or student.get("resume_text", "")],
        backend=metadata.get("backend", "hashing"),
        dimension=int(metadata.get("dimension", 384)),
        model_name=metadata.get("model_name", ""),
    )[0]
    return [{"job_id": job_ids[idx], "retrieval_score": score} for idx, score in cosine_top_k(query, matrix, top_k)]
