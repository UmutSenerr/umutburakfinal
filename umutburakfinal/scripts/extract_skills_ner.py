"""Run NER skill extraction over all jobs and cache the result (Week 5).

Extracts skills from each job with src/matching/skill_ner.py and writes
data/processed/job_skills_ner.json (job_uid -> [skills]). Also prints a
comparison against the 49-word dictionary extractor to show the coverage gain.

Runs in the training venv (torch/transformers). CPU extraction over ~300 jobs
takes a few minutes; the cache makes the API instant afterwards.

USAGE
    .venv-train/Scripts/python scripts/extract_skills_ner.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.dataset import load_jobs, job_text  # noqa: E402
from src.matching.matcher import extract_job_skills  # dictionary baseline  # noqa: E402
from src.matching import skill_ner  # noqa: E402

OUT_PATH = Path("data/processed/job_skills_ner.json")


def main() -> None:
    if not skill_ner.is_available():
        print("transformers/torch not available (run in the training venv).", file=sys.stderr)
        sys.exit(1)

    jobs = load_jobs()
    print(f"extracting skills from {len(jobs)} jobs with NER (model warming up)...\n")

    cache = {}
    dict_total, ner_total, ner_only_total = 0, 0, 0
    samples = []
    for i, job in enumerate(jobs, 1):
        ner_skills = skill_ner.extract_skills(job_text(job))
        cache[job.uid] = ner_skills

        dict_skills = extract_job_skills(job)
        dict_total += len(dict_skills)
        ner_total += len(ner_skills)
        dict_lower = {s.lower() for s in dict_skills}
        ner_only = [s for s in ner_skills if s.lower() not in dict_lower]
        ner_only_total += len(ner_only)

        if i <= 4:
            samples.append((job.title, dict_skills, ner_skills))
        if i % 25 == 0 or i == len(jobs):
            print(f"  {i}/{len(jobs)} işlendi")

    OUT_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== örnek karşılaştırma (sözlük vs NER) ===")
    for title, ds, ns in samples:
        print(f"\n{title[:50]}")
        print(f"  sözlük ({len(ds)}): {ds}")
        print(f"  NER   ({len(ns)}): {ns}")

    n = len(jobs)
    print("\n=== özet ===")
    print(f"  ilan başına ortalama beceri — sözlük: {dict_total/n:.1f} | NER: {ner_total/n:.1f}")
    print(f"  NER'in sözlükte OLMAYAN yakaladığı toplam beceri: {ner_only_total}")
    print(f"  önbellek -> {OUT_PATH}")


if __name__ == "__main__":
    main()
