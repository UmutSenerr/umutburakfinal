"""Week 1 entry point: collect software/computer-eng job listings.

Usage:
    python scripts/collect_jobs.py --limit 300
    python scripts/collect_jobs.py --limit 300 --sources jobicy,remotive
    python scripts/collect_jobs.py --sources jobicy

Run from the project root so the data/ paths resolve correctly.

Sources note: Remotive's free API now returns a fixed ~28-job sample and
ignores its category filter, so Jobicy (which honours industry=engineering
and returns ~100 real listings) is the default primary source. Both are free
and need no auth. Listings are de-duplicated by uid across sources.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# make `src` importable when running the script directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fetchers.remotive import RemotiveFetcher  # noqa: E402
from src.fetchers.jobicy import JobicyFetcher  # noqa: E402
from src.fetchers.arbeitnow import ArbeitnowFetcher  # noqa: E402
from src.storage.store import save_raw, upsert_processed  # noqa: E402

SOURCES = {
    "jobicy": JobicyFetcher,
    "arbeitnow": ArbeitnowFetcher,
    "remotive": RemotiveFetcher,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect job listings.")
    ap.add_argument("--limit", type=int, default=300, help="max jobs per source")
    ap.add_argument(
        "--sources",
        default="jobicy,remotive",
        help="comma-separated source names: " + ", ".join(SOURCES),
    )
    args = ap.parse_args()

    names = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        ap.error(f"unknown source(s): {unknown}. Choose from {list(SOURCES)}")

    all_listings = []
    for name in names:
        fetcher = SOURCES[name]()
        print(f"Fetching up to {args.limit} jobs from {name}...")
        try:
            raw, listings = fetcher.collect(limit=args.limit)
        except Exception as exc:  # a dead source shouldn't kill the whole run
            print(f"  [error] {name} failed: {exc}")
            continue
        raw_path = save_raw(fetcher.source_name, raw)
        print(f"  raw payload saved   -> {raw_path}")
        print(f"  parsed listings     -> {len(listings)}")
        all_listings.extend(listings)

    added, skipped = upsert_processed(all_listings)
    print(f"\nTotal parsed across sources -> {len(all_listings)}")
    print(f"  added to processed  -> {added}")
    print(f"  duplicates skipped  -> {skipped}")


if __name__ == "__main__":
    main()
