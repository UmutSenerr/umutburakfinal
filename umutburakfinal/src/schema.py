"""Canonical data schema for the whole pipeline.

Every fetcher, no matter the source, must produce a `JobListing`.
Fields that later weeks fill in (NER skills, structured requirements)
are declared here now with sane defaults so the contract is stable.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


@dataclass
class JobListing:
    # --- identity / provenance ---
    source: str                      # e.g. "remotive"
    source_id: str                   # id within that source
    url: str

    # --- core content ---
    title: str
    company_name: str
    description_text: str            # HTML stripped, plain text

    # --- context we agreed to collect (company + framing) ---
    company_description: str = ""    # "about the company" if available
    category: str = ""               # e.g. "software-dev"
    seniority: str = ""              # filled later; "" = unknown
    location: str = ""
    job_type: str = ""               # full_time, contract, ...
    tags: list[str] = field(default_factory=list)  # source-provided tags
    salary_raw: str = ""

    # --- filled by LATER weeks (kept here so schema is stable) ---
    must_have: list[str] = field(default_factory=list)   # Week 2/8: structured reqs
    nice_to_have: list[str] = field(default_factory=list)
    skills_extracted: list[str] = field(default_factory=list)  # Week 5: NER

    # --- bookkeeping ---
    published_at: str = ""
    collected_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def uid(self) -> str:
        """Stable de-duplication key across runs."""
        return f"{self.source}:{self.source_id}"
