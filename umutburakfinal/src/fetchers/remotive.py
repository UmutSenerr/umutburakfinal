"""Remotive fetcher — free, no auth, legal JSON API.

API: https://remotive.com/api/remote-jobs?category=software-dev&limit=N
Docs: https://github.com/remotive-com/remote-jobs-api

Descriptions come as HTML, so we strip them to plain text here.
Company "about" text isn't a dedicated field on Remotive, so we leave
company_description empty for now and enrich it in Week 2 if needed.
"""
from __future__ import annotations

import requests
from bs4 import BeautifulSoup

from .base import BaseFetcher
from ..schema import JobListing

API_URL = "https://remotive.com/api/remote-jobs"
DEFAULT_CATEGORY = "software-dev"  # covers software / computer eng roles


def _html_to_text(html: str) -> str:
    if not html:
        return ""
    text = BeautifulSoup(html, "html.parser").get_text(separator="\n")
    # collapse excessive blank lines
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


class RemotiveFetcher(BaseFetcher):
    source_name = "remotive"

    def __init__(self, category: str = DEFAULT_CATEGORY, timeout: int = 30):
        self.category = category
        self.timeout = timeout

    def fetch_raw(self, limit: int) -> list[dict]:
        params = {"category": self.category, "limit": limit}
        resp = requests.get(API_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        return payload.get("jobs", [])

    def parse(self, raw_job: dict) -> JobListing:
        return JobListing(
            source=self.source_name,
            source_id=str(raw_job.get("id", "")),
            url=raw_job.get("url", ""),
            title=raw_job.get("title", "").strip(),
            company_name=raw_job.get("company_name", "").strip(),
            description_text=_html_to_text(raw_job.get("description", "")),
            category=raw_job.get("category", ""),
            location=raw_job.get("candidate_required_location", ""),
            job_type=raw_job.get("job_type", ""),
            tags=list(raw_job.get("tags", []) or []),
            salary_raw=raw_job.get("salary", "") or "",
            published_at=raw_job.get("publication_date", ""),
        )
