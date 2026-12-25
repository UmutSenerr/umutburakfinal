"""Arbeitnow fetcher — free, no auth, paginated (volume source).

API: https://www.arbeitnow.com/api/job-board-api?page=N
Docs: https://documenter.getpostman.com/view/18545278/UVJbJdKh

Why this source: Jobicy/Remotive are clean but cap at ~100/28 jobs. Arbeitnow
is a general job board with real pagination (thousands of postings), so it's
our volume lever. The catch: it's a mixed board (lots of non-tech, many German
listings) and its `search` param does NOT actually filter. So we page through
and keep only software/engineering roles with a client-side title/tag filter
(~15% of postings qualify). Descriptions arrive as HTML, stripped here.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

from .base import BaseFetcher
from ..schema import JobListing

API_URL = "https://www.arbeitnow.com/api/job-board-api"
USER_AGENT = "cv-matcher/0.1 (research project)"

# A posting is kept only if its title/tags look like a software/eng role.
_TECH = re.compile(
    r"\b(developer|engineer|software|backend|back-end|frontend|front-end|"
    r"full.?stack|devops|sre|data scientist|data engineer|machine learning|"
    r"ml engineer|python|java|javascript|typescript|react|node|golang|rust|"
    r"kubernetes|cloud|programmer|mobile|android|ios|qa|security engineer)\b",
    re.I,
)


def _html_to_text(html: str) -> str:
    if not html:
        return ""
    text = BeautifulSoup(html, "html.parser").get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _is_tech(raw: dict) -> bool:
    hay = (raw.get("title", "") or "") + " " + " ".join(raw.get("tags", []) or [])
    return bool(_TECH.search(hay))


class ArbeitnowFetcher(BaseFetcher):
    source_name = "arbeitnow"

    def __init__(self, max_pages: int = 40, timeout: int = 30, tech_only: bool = True,
                 delay: float = 1.5):
        self.max_pages = max_pages
        self.timeout = timeout
        self.tech_only = tech_only
        self.delay = delay  # politeness gap between pages; the API 429s if hammered

    def fetch_raw(self, limit: int) -> list[dict]:
        """Page through the board, keeping tech roles until we hit `limit`.

        On a 429 we back off once, then stop and keep what we already have
        rather than failing the run (partial volume beats no volume).
        """
        headers = {"User-Agent": USER_AGENT}
        kept: list[dict] = []
        for page in range(1, self.max_pages + 1):
            try:
                resp = requests.get(API_URL, params={"page": page}, headers=headers, timeout=self.timeout)
                resp.raise_for_status()
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 429:
                    print(f"    arbeitnow rate-limited at page {page}; backing off 10s...")
                    time.sleep(10)
                    try:
                        resp = requests.get(API_URL, params={"page": page}, headers=headers, timeout=self.timeout)
                        resp.raise_for_status()
                    except requests.HTTPError:
                        print(f"    still limited; stopping with {len(kept)} jobs so far.")
                        break
                else:
                    raise
            data = resp.json().get("data", [])
            if not data:
                break
            for raw in data:
                if not self.tech_only or _is_tech(raw):
                    kept.append(raw)
            if len(kept) >= limit:
                break
            time.sleep(self.delay)
        return kept[:limit]

    def parse(self, raw_job: dict) -> JobListing:
        created = raw_job.get("created_at")
        published = ""
        if isinstance(created, int):
            published = datetime.fromtimestamp(created, tz=timezone.utc).isoformat()
        job_types = raw_job.get("job_types", []) or []
        return JobListing(
            source=self.source_name,
            source_id=str(raw_job.get("slug", "")),
            url=raw_job.get("url", ""),
            title=(raw_job.get("title") or "").strip(),
            company_name=(raw_job.get("company_name") or "").strip(),
            description_text=_html_to_text(raw_job.get("description", "")),
            category="engineering",
            location=raw_job.get("location", "") or ("Remote" if raw_job.get("remote") else ""),
            job_type=", ".join(job_types),
            tags=list(raw_job.get("tags", []) or []),
            published_at=published,
        )
