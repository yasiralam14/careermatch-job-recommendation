from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


TOKEN_RE = re.compile(r"[a-z0-9+#.]+")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def clean_text(value: object) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()
    return text


def tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(clean_text(text).lower()) if tok not in STOPWORDS]


def split_skills(value: object) -> list[str]:
    if value is None:
        return []
    raw = clean_text(value)
    if not raw:
        return []
    skills: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,;|/]", raw):
        skill = clean_text(part).strip(" -")
        if not skill:
            continue
        key = skill.lower()
        if key not in seen:
            seen.add(key)
            skills.append(skill)
    return skills


def normalize_location(value: object) -> str:
    text = clean_text(value)
    return re.sub(r"\s*,\s*", ", ", text)


def infer_seniority(title: str, job_level: str = "") -> str:
    haystack = f"{title} {job_level}".lower()
    if any(term in haystack for term in ("intern", "internship", "co-op", "student")):
        return "intern"
    if any(term in haystack for term in ("entry", "junior", "associate", "new grad")):
        return "entry"
    if any(term in haystack for term in ("senior", "sr.", "lead", "principal", "staff")):
        return "senior"
    if any(term in haystack for term in ("manager", "director", "head", "vp", "chief")):
        return "manager"
    return "mid"


def infer_education(skills: Iterable[str], title: str = "") -> str:
    haystack = " ".join([title, *skills]).lower()
    if any(term in haystack for term in ("phd", "doctorate")):
        return "phd"
    if any(term in haystack for term in ("master", "mba", "ms degree")):
        return "masters"
    if any(term in haystack for term in ("bachelor", "bs degree", "ba degree")):
        return "bachelors"
    if any(term in haystack for term in ("high school", "ged")):
        return "high_school"
    return "unspecified"


def jaccard_text(left: str, right: str) -> float:
    a, b = set(tokenize(left)), set(tokenize(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def top_terms(texts: Iterable[str], limit: int = 50) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    return [term for term, _ in counts.most_common(limit)]

