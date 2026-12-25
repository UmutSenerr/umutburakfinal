"""Fetcher interface. Add a new source by subclassing BaseFetcher.

Keeping fetch() (network, returns raw dicts) separate from parsing
means we can save raw payloads for reproducibility and re-parse later
without re-hitting the API.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..schema import JobListing


class BaseFetcher(ABC):
    source_name: str = "base"

    @abstractmethod
    def fetch_raw(self, limit: int) -> list[dict]:
        """Return raw source-specific job dicts (no transformation)."""
        raise NotImplementedError

    @abstractmethod
    def parse(self, raw_job: dict) -> JobListing:
        """Map one raw job dict into the canonical JobListing schema."""
        raise NotImplementedError

    def collect(self, limit: int) -> tuple[list[dict], list[JobListing]]:
        """Fetch then parse. Returns (raw_payloads, parsed_listings)."""
        raw = self.fetch_raw(limit)
        parsed: list[JobListing] = []
        for r in raw:
            try:
                parsed.append(self.parse(r))
            except Exception as exc:  # never let one bad row kill the run
                print(f"[warn] skipped a {self.source_name} job: {exc}")
        return raw, parsed
