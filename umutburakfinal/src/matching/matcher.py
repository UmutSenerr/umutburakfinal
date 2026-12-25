"""Baseline keyword matching between a candidate's skills and job listings.

This is a placeholder for the bi-encoder/cross-encoder matcher planned for
Week 6-7. It only does case-insensitive substring matching against a static
skill vocabulary, so scores are a rough relevance signal, not a semantic one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..parsing.cv_parser import find_skills
from ..schema import JobListing
from .skills_vocab import SKILLS_VOCAB


# Skill names that are also everyday words ("go", "the rest of"): in a job ad
# they only count when written as a name.
_WRITTEN_AS_NAME = {
    "Go": re.compile(r"\bGo\b(?![- ](?:to|here|[Ll]ive|beyond)\b)|\b[Gg]olang\b"),
    "REST": re.compile(r"\bREST\b|\b[Rr][Ee][Ss][Tt](?:ful\b|[- ]?(?:api|API|Api))"),
}


def extract_job_skills(job: JobListing) -> list[str]:
    """Return canonical skill names found in a job's title/description/tags."""
    haystack = " ".join(
        [job.title, job.description_text, job.company_description, " ".join(job.tags)]
    )
    return [s for s in find_skills(haystack)
            if s not in _WRITTEN_AS_NAME or _WRITTEN_AS_NAME[s].search(haystack)]


def normalize_user_skills(raw_skills: list[str]) -> list[str]:
    """Map free-text user skills onto the canonical vocabulary where possible."""
    normalized = []
    for skill in raw_skills:
        skill_lower = skill.strip().lower()
        if not skill_lower:
            continue
        matched_canonical = None
        for canonical, surface_forms in SKILLS_VOCAB.items():
            if skill_lower == canonical.lower() or skill_lower in surface_forms:
                matched_canonical = canonical
                break
        normalized.append(matched_canonical or skill.strip())
    return normalized


@dataclass
class MatchResult:
    job: JobListing
    score: float
    matched_skills: list[str]
    missing_skills: list[str]


def match_jobs(user_skills: list[str], jobs: list[JobListing], top_n: int = 20) -> list[MatchResult]:
    normalized_user_skills = normalize_user_skills(user_skills)
    user_skills_set = {s.lower() for s in normalized_user_skills}

    results = []
    for job in jobs:
        job_skills = extract_job_skills(job)
        if not job_skills:
            continue
        job_skills_lower = {s.lower(): s for s in job_skills}
        matched = [job_skills_lower[s] for s in job_skills_lower if s in user_skills_set]
        missing = [job_skills_lower[s] for s in job_skills_lower if s not in user_skills_set]
        score = len(matched) / len(job_skills_lower)
        if matched:
            results.append(MatchResult(job=job, score=score, matched_skills=matched, missing_skills=missing))

    results.sort(key=lambda r: (r.score, len(r.matched_skills)), reverse=True)
    return results[:top_n]
