"""Persistence. Two things get saved per run:

1. Raw payload  -> data/raw/<source>_<timestamp>.json   (reproducibility)
2. Normalized   -> data/processed/jobs.jsonl             (the working set)

The processed store is JSONL and de-duplicated by JobListing.uid so you
can run collection repeatedly (e.g. daily) without piling up duplicates.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..schema import JobListing

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/jobs.jsonl")


def save_raw(source: str, raw: list[dict]) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RAW_DIR / f"{source}_{ts}.json"
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _load_existing_uids() -> set[str]:
    if not PROCESSED_PATH.exists():
        return set()
    uids = set()
    for line in PROCESSED_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            uids.add(json.loads(line)["uid"])
    return uids


def upsert_processed(listings: list[JobListing]) -> tuple[int, int]:
    """Append new listings, skip ones already stored. Returns (added, skipped)."""
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_uids()
    added = skipped = 0
    with PROCESSED_PATH.open("a", encoding="utf-8") as f:
        for job in listings:
            if job.uid in existing:
                skipped += 1
                continue
            record = job.to_dict()
            record["uid"] = job.uid
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            existing.add(job.uid)
            added += 1
    return added, skipped
