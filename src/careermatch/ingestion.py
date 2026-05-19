from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path
from typing import Any

from .text import clean_text, infer_education, infer_seniority, normalize_location, split_skills


csv.field_size_limit(1024 * 1024 * 64)


POSTING_HINTS = ("posting", "linkedin_job", "job_posting", "jobs")
SKILL_HINTS = ("skill",)


def stable_id(value: str, prefix: str) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _normalize_row(row: dict[str, Any]) -> dict[str, str]:
    return {clean_text(k).lower().strip(): clean_text(v) for k, v in row.items()}


def _find_csv(raw_dir: Path, hints: tuple[str, ...]) -> Path | None:
    candidates = sorted(raw_dir.glob("*.csv"))
    for path in candidates:
        name = path.name.lower()
        if any(hint in name for hint in hints):
            return path
    return candidates[0] if candidates else None


def _reservoir_sample_postings(path: Path, sample_size: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    reservoir: list[dict[str, str]] = []
    seen = 0
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = _normalize_row(raw_row)
            link = row.get("job_link", "")
            title = row.get("job_title", "")
            company = row.get("company") or row.get("company_name", "")
            if not link or not title or not company:
                continue
            seen += 1
            if len(reservoir) < sample_size:
                reservoir.append(row)
            else:
                idx = rng.randrange(seen)
                if idx < sample_size:
                    reservoir[idx] = row
    return reservoir


def _read_skills_for_links(path: Path | None, links: set[str]) -> dict[str, list[str]]:
    if path is None:
        return {}
    skills_by_link: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = _normalize_row(raw_row)
            link = row.get("job_link", "")
            if link in links:
                skills_by_link[link] = split_skills(row.get("job_skills") or row.get("job_skill"))
    return skills_by_link


def _synthetic_jobs(sample_size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    titles = [
        "Machine Learning Intern",
        "Data Analyst",
        "Software Engineer",
        "Product Analyst",
        "NLP Research Assistant",
        "Business Intelligence Developer",
        "Cloud Engineer",
        "Cybersecurity Analyst",
    ]
    cities = ["New York, NY", "San Francisco, CA", "Austin, TX", "Seattle, WA", "Remote"]
    skill_pool = {
        "Machine Learning Intern": ["Python", "Machine Learning", "NLP", "PyTorch", "SQL"],
        "Data Analyst": ["SQL", "Tableau", "Excel", "Statistics", "Python"],
        "Software Engineer": ["Python", "Java", "APIs", "Docker", "Git"],
        "Product Analyst": ["SQL", "A/B Testing", "Analytics", "Communication", "Product"],
        "NLP Research Assistant": ["NLP", "Transformers", "Python", "PyTorch", "Research"],
        "Business Intelligence Developer": ["SQL", "Power BI", "ETL", "Data Modeling", "Dashboards"],
        "Cloud Engineer": ["AWS", "Docker", "Kubernetes", "Terraform", "Linux"],
        "Cybersecurity Analyst": ["Security", "Python", "SIEM", "Networking", "Risk"],
    }
    jobs = []
    for idx in range(sample_size):
        title = rng.choice(titles)
        skills = rng.sample(skill_pool[title], k=min(4, len(skill_pool[title])))
        link = f"synthetic://job/{idx}"
        jobs.append(
            {
                "job_id": stable_id(link, "job"),
                "job_link": link,
                "title": title,
                "company": f"Company {idx % 30}",
                "location": rng.choice(cities),
                "job_level": infer_seniority(title),
                "job_type": rng.choice(["Onsite", "Hybrid", "Remote"]),
                "skills": skills,
                "required_education": infer_education(skills, title),
                "text": build_job_text(title, f"Company {idx % 30}", rng.choice(cities), skills),
                "source": "synthetic",
            }
        )
    return jobs


def build_job_text(title: str, company: str, location: str, skills: list[str]) -> str:
    skill_text = ", ".join(skills[:30])
    return clean_text(f"{title} at {company}. Location: {location}. Skills: {skill_text}")


def load_jobs(raw_dir: Path, sample_size: int, seed: int) -> list[dict]:
    postings_path = _find_csv(raw_dir, POSTING_HINTS)
    if postings_path is None:
        return _synthetic_jobs(sample_size, seed)

    postings = _reservoir_sample_postings(postings_path, sample_size, seed)
    links = {row["job_link"] for row in postings}
    skill_candidates = [p for p in sorted(raw_dir.glob("*.csv")) if p != postings_path]
    skill_path = next((p for p in skill_candidates if any(h in p.name.lower() for h in SKILL_HINTS)), None)
    skills_by_link = _read_skills_for_links(skill_path, links)

    jobs: list[dict] = []
    for row in postings:
        link = row["job_link"]
        title = row.get("job_title", "")
        company = row.get("company") or row.get("company_name", "")
        location = normalize_location(row.get("job_location") or row.get("city") or row.get("search_city"))
        skills = skills_by_link.get(link, [])
        job_level = row.get("job_level") or infer_seniority(title)
        canonical = {
            "job_id": stable_id(link, "job"),
            "job_link": link,
            "title": title,
            "company": company,
            "location": location,
            "search_city": row.get("search_city", ""),
            "search_country": row.get("search_country", ""),
            "search_position": row.get("search_position", ""),
            "job_level": job_level,
            "seniority": infer_seniority(title, job_level),
            "job_type": row.get("job_type", ""),
            "first_seen": row.get("first_seen", ""),
            "skills": skills,
            "required_education": infer_education(skills, title),
            "text": build_job_text(title, company, location, skills),
            "source": postings_path.name,
        }
        jobs.append(canonical)
    return jobs

