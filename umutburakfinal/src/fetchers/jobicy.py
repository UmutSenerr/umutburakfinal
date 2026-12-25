"""Jobicy fetcher — free, no auth, legal JSON API.

API: https://jobicy.com/api/v2/remote-jobs?count=N&industry=engineering
Docs: https://jobicy.com/jobs-rss-feed (JSON variant of the same feed)

Why this source exists alongside Remotive: as of 2026 Remotive's free API
returns a fixed ~28-job sample and ignores the `category` filter, which is
far too little (and too off-topic) to train a matcher on. Jobicy's free API
honours `industry=engineering`, returns ~100 real software/eng listings, and
even carries a seniority level (`jobLevel`) we can map into the schema.

Descriptions arrive as HTML, stripped to plain text here (same as Remotive).
"""
from __future__ import annotations

import requests
from bs4 import BeautifulSoup

from .base import BaseFetcher
from ..schema import JobListing

API_URL = "https://jobicy.com/api/v2/remote-jobs"
DEFAULT_INDUSTRY = "engineering"  # software / computer eng roles
USER_AGENT = "cv-matcher/0.1 (research project)"

# Jobicy's free-text jobLevel -> our normalized seniority vocabulary.
_SENIORITY_MAP = {
    "any": "",
    "entry-level, junior": "junior",
    "junior": "junior",
    "midweight": "mid",
    "senior": "senior",
    "director": "lead",
    "management": "lead",
}


def _html_to_text(html: str) -> str:
    if not html:
        return ""
    text = BeautifulSoup(html, "html.parser").get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _normalize_seniority(raw_level: str) -> str:
    return _SENIORITY_MAP.get((raw_level or "").strip().lower(), "")


def _first(value) -> str:
    """Jobicy returns some fields as single-item lists (jobIndustry, jobType)."""
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value or "")


class JobicyFetcher(BaseFetcher):
    source_name = "jobicy"

    def __init__(self, industry: str = DEFAULT_INDUSTRY, timeout: int = 30):
        self.industry = industry
        self.timeout = timeout

    def fetch_raw(self, limit: int) -> list[dict]:
        # Jobicy caps `count` at 50 per docs but tolerates up to 100 in practice.
        params = {"count": min(limit, 100), "industry": self.industry}
        resp = requests.get(
            API_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json().get("jobs", [])

    def parse(self, raw_job: dict) -> JobListing:
        return JobListing(
            source=self.source_name,
            source_id=str(raw_job.get("id", "")),
            url=raw_job.get("url", ""),
            title=(raw_job.get("jobTitle") or "").strip(),
            company_name=(raw_job.get("companyName") or "").strip(),
            description_text=_html_to_text(raw_job.get("jobDescription", "")),
            category=_first(raw_job.get("jobIndustry")),
            seniority=_normalize_seniority(raw_job.get("jobLevel", "")),
            location=raw_job.get("jobGeo", "") or "",
            job_type=_first(raw_job.get("jobType")),
            tags=[],  # Jobicy has no per-job tag list; skills come from NER later
            salary_raw=self._salary(raw_job),
            published_at=raw_job.get("pubDate", "") or "",
        )

    @staticmethod
    def _salary(raw_job: dict) -> str:
        lo, hi = raw_job.get("salaryMin"), raw_job.get("salaryMax")
        cur = raw_job.get("salaryCurrency", "") or ""
        per = raw_job.get("salaryPeriod", "") or ""
        if not lo and not hi:
            return ""
        rng = f"{lo}-{hi}" if lo and hi else str(lo or hi)
        return f"{rng} {cur} /{per}".strip()
