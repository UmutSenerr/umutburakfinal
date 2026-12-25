"""LLM enrichment: structured requirements + graded synthetic profiles.

Runs against a LOCAL Ollama model (no API key, no cost, fully offline). It does
two roadmap jobs in one call per listing:

  Week 2  — structure each job's free text into `must_have` / `nice_to_have`
            skills (fills the schema fields keyword matching can't).
  Week 6-7 data — generate 3 *graded* synthetic candidate profiles per job
            (~90% / ~50% / ~20% fit). These graded (profile, job, score) triples
            are the real training/eval signal the weak self-retrieval labels in
            src/matching/dataset.py can't provide.

ETHICS NOTE: these profiles are explicitly SYNTHETIC training data. This does
not contradict the product rule that the *CV generator* never invents skills a
real user lacks — that rule is about real users; this is labeled synthetic data
for training the matcher.

Outputs (JSONL, appended, de-duplicated by job_uid):
  data/processed/enriched.jsonl      {job_uid, must_have, nice_to_have}
  data/processed/graded_pairs.jsonl  {job_uid, match_level, profile, skills, ...}

The graded pairs feed:
  - training: high-level (≈90) profiles are strong positives; low (≈20) are
    hard negatives for the cross-encoder reranker.
  - eval: dataset.load_graded_eval_examples() turns level>=70 profiles into
    eval examples that src/matching/evaluate.py scores directly.

PREREQ: Ollama running locally with a model pulled, e.g.:
    ollama pull qwen2.5-coder:3b
    ollama serve            # usually already running
Uses Ollama's structured-output `format` param so the JSON validates against
the schema. Small models (3B) give rougher labels than a frontier model; use a
larger tag (e.g. --model qwen2.5:14b) if you have it for better quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel, Field, ValidationError  # noqa: E402

from src.matching.dataset import load_jobs, job_text  # noqa: E402

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5-coder:3b"
ENRICHED_PATH = Path("data/processed/enriched.jsonl")
GRADED_PATH = Path("data/processed/graded_pairs.jsonl")


# --- structured output schema (what the model must return per job) ---

class GradedProfile(BaseModel):
    match_level: int = Field(description="Approximate % fit for the job: 90, 50, or 20")
    summary: str = Field(description="One-line candidate summary")
    skills: list[str] = Field(description="Candidate's skills")
    experience: list[str] = Field(description="2-4 short experience bullet points")


class JobEnrichment(BaseModel):
    must_have: list[str] = Field(description="Skills the job clearly requires")
    nice_to_have: list[str] = Field(description="Skills that are a plus, not required")
    profiles: list[GradedProfile] = Field(
        description="Exactly 3 synthetic profiles at match_level 90, 50, and 20"
    )


SYSTEM = (
    "You structure software job listings and generate synthetic candidate profiles "
    "for training a job-matching model. For each job: (1) extract required vs "
    "nice-to-have skills from the text, and (2) invent exactly 3 realistic candidate "
    "profiles at match_level 90, 50, and 20. The 90 profile has almost all must-haves; "
    "the 50 has some; the 20 is a plausible but weak match (adjacent field or only one "
    "shared skill). Profiles are synthetic training data, so inventing them is expected. "
    "Keep skills concrete (Python, Docker, React), not vague. Reply with JSON only."
)


def already_enriched_uids() -> set[str]:
    if not ENRICHED_PATH.exists():
        return set()
    uids = set()
    for line in ENRICHED_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            uids.add(json.loads(line)["job_uid"])
    return uids


def enrich_one(model: str, job, timeout: int) -> JobEnrichment:
    payload = {
        "model": model,
        "stream": False,
        "format": JobEnrichment.model_json_schema(),
        "options": {"temperature": 0.4},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Job listing:\n\n{job_text(job)}"},
        ],
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    content = resp.json()["message"]["content"]
    return JobEnrichment.model_validate_json(content)


def main() -> None:
    ap = argparse.ArgumentParser(description="Local-LLM enrichment + synthetic graded profiles.")
    ap.add_argument("--limit", type=int, default=None, help="max jobs (test with a few first)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag")
    ap.add_argument("--timeout", type=int, default=180, help="per-request timeout (s)")
    args = ap.parse_args()

    # Fail early with a clear message if Ollama isn't reachable.
    try:
        requests.get("http://localhost:11434/api/tags", timeout=5).raise_for_status()
    except Exception as exc:
        print(f"ERROR: Ollama not reachable at localhost:11434 ({exc}).\n"
              "Start it with `ollama serve` and pull a model, e.g. "
              "`ollama pull qwen2.5-coder:3b`.", file=sys.stderr)
        sys.exit(1)

    jobs = load_jobs()
    done = already_enriched_uids()
    todo = [j for j in jobs if j.uid not in done]
    if args.limit:
        todo = todo[: args.limit]

    print(f"jobs total {len(jobs)} | already enriched {len(done)} | to do {len(todo)}")
    print(f"model {args.model} (local Ollama, no API key)\n")

    ENRICHED_PATH.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    with ENRICHED_PATH.open("a", encoding="utf-8") as ef, GRADED_PATH.open("a", encoding="utf-8") as gf:
        for i, job in enumerate(todo, 1):
            try:
                result = enrich_one(args.model, job, args.timeout)
            except (requests.RequestException, ValidationError, KeyError, json.JSONDecodeError) as exc:
                print(f"  [{i}/{len(todo)}] {job.uid} failed: {type(exc).__name__}: {exc}",
                      file=sys.stderr)
                fail += 1
                continue

            ef.write(json.dumps({
                "job_uid": job.uid,
                "must_have": result.must_have,
                "nice_to_have": result.nice_to_have,
            }, ensure_ascii=False) + "\n")
            ef.flush()

            for p in result.profiles:
                gf.write(json.dumps({
                    "job_uid": job.uid,
                    "match_level": p.match_level,
                    "summary": p.summary,
                    "skills": p.skills,
                    "experience": p.experience,
                    "profile": "Beceriler: " + ", ".join(p.skills),
                }, ensure_ascii=False) + "\n")
            gf.flush()

            ok += 1
            print(f"  [{i}/{len(todo)}] {job.uid}  must={len(result.must_have)} "
                  f"nice={len(result.nice_to_have)} profiles={len(result.profiles)}")

    print(f"\ndone: {ok} enriched, {fail} failed")
    print(f"  requirements -> {ENRICHED_PATH}")
    print(f"  graded pairs -> {GRADED_PATH}")


if __name__ == "__main__":
    main()
