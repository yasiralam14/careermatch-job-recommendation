from __future__ import annotations

from .config import load_config, project_path
from .recommend import RecommendationService


def create_app():
    try:
        from fastapi import FastAPI, HTTPException
    except ModuleNotFoundError as exc:
        raise RuntimeError("FastAPI is not installed. Run `pip install -r requirements.txt`.") from exc

    config = load_config()
    service = RecommendationService(project_path(config, "processed_dir"), project_path(config, "models_dir"))
    app = FastAPI(title="CareerMatch API", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "num_jobs": len(service.jobs), "num_students": len(service.students)}

    @app.get("/recommend")
    def recommend(student_id: str, top_k: int = 10):
        try:
            return {"student_id": student_id, "recommendations": service.recommend(student_id, top_k=top_k)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()

