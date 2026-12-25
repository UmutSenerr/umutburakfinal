"""Import real resumes (Kaggle "Resume Dataset") into the project.

Source: a Kaggle archive containing Resume/Resume.csv with columns
ID, Resume_str, Resume_html, Category (2484 resumes across 24 categories).

We keep only software-relevant categories and write a lean JSONL so the rest
of the pipeline doesn't depend on the download path. Real resume TEXT is the
value here; the dataset has no (resume, job) match labels, so these are used
as realistic *queries* — scored against our jobs by an LLM judge later
(scripts/judge_pairs.py), not as ready-made training labels.

PII note: resumes may contain names/emails. This keeps them local under
data/processed/ and does not publish them. Anonymize before any demo/share.

USAGE
    python scripts/import_resumes.py --zip C:/Users/you/Downloads/archive.zip
    python scripts/import_resumes.py --csv path/to/Resume.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

OUT_PATH = Path("data/processed/resumes.jsonl")
TECH_CATEGORIES = {"INFORMATION-TECHNOLOGY", "ENGINEERING"}
CSV_IN_ZIP = "Resume/Resume.csv"
MAX_CHARS = 2500  # trim very long resumes so LLM prompts stay cheap


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def read_rows(args) -> tuple[list[dict], list[str]]:
    if args.zip:
        z = zipfile.ZipFile(args.zip)
        name = CSV_IN_ZIP if CSV_IN_ZIP in z.namelist() else next(
            (n for n in z.namelist() if n.lower().endswith("resume.csv")), None
        )
        if not name:
            print("Resume.csv not found in the zip.", file=sys.stderr)
            sys.exit(1)
        raw = z.read(name).decode("utf-8", errors="replace")
    else:
        raw = Path(args.csv).read_text(encoding="utf-8", errors="replace")
    rd = csv.DictReader(io.StringIO(raw))
    return list(rd), rd.fieldnames or []


def main() -> None:
    ap = argparse.ArgumentParser(description="Import tech resumes into data/processed/resumes.jsonl")
    ap.add_argument("--zip", help="path to the Kaggle archive.zip")
    ap.add_argument("--csv", help="path to Resume.csv (if already unzipped)")
    ap.add_argument("--categories", default=",".join(sorted(TECH_CATEGORIES)),
                    help="comma-separated categories to keep")
    args = ap.parse_args()
    if not args.zip and not args.csv:
        ap.error("give --zip or --csv")

    keep = {c.strip().upper() for c in args.categories.split(",") if c.strip()}
    rows, fields = read_rows(args)
    text_col = "Resume_str" if "Resume_str" in fields else fields[1]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            if r.get("Category", "").strip().upper() not in keep:
                continue
            text = clean(r.get(text_col, ""))
            if len(text) < 100:
                continue
            f.write(json.dumps({
                "resume_id": str(r.get("ID", "")).strip(),
                "category": r.get("Category", "").strip(),
                "text": text[:MAX_CHARS],
            }, ensure_ascii=False) + "\n")
            written += 1

    print(f"kept categories: {sorted(keep)}")
    print(f"resumes written: {written} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
