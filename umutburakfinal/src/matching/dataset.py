"""Weak-supervision dataset for training the matcher (roadmap Week 6-7).

We have no human relevance labels yet, so we bootstrap them. The working
assumption (a deliberate, documented weak label):

    A candidate whose skills are exactly a job's required skills is a
    strong match for that job.

From each job we synthesize a "profile text" out of the skills we can extract
(via the Week-2 keyword vocabulary) and pair it with that job's description.
These (profile, job) pairs become positives; in-batch negatives during
training supply the contrast. This is intentionally noisy: it gives the
model a signal to start from, to be replaced/augmented later by synthetic
LLM-graded profiles and a small hand-labeled set (see build_eval_examples).

Nothing here needs torch; it runs today so you can inspect the pairs before
committing to training.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

from ..schema import JobListing
from .matcher import extract_job_skills

PROCESSED_PATH = Path("data/processed/jobs.jsonl")
PAIRS_PATH = Path("data/processed/train_pairs.jsonl")
GRADED_PATH = Path("data/processed/graded_pairs.jsonl")

MIN_SKILLS = 3  # jobs with fewer extracted skills are too thin to learn from


def load_jobs(path: Path = PROCESSED_PATH) -> list[JobListing]:
    jobs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        record.pop("uid", None)
        jobs.append(JobListing(**record))
    return jobs


def profile_text_from_skills(skills: list[str]) -> str:
    """Render a skill list as the kind of short profile a user would type."""
    return "Beceriler: " + ", ".join(skills)


def job_text(job: JobListing) -> str:
    """The passage side of a pair: title + company + description, trimmed."""
    body = job.description_text[:1500]
    return f"{job.title} — {job.company_name}\n{body}"


@dataclass
class TrainPair:
    profile: str          # query side
    job_text: str         # positive passage side
    job_uid: str          # provenance, so we can trace/debug a pair
    skills: list[str]     # the weak label's basis


def build_weak_pairs(jobs: list[JobListing], min_skills: int = MIN_SKILLS) -> list[TrainPair]:
    pairs = []
    for job in jobs:
        skills = extract_job_skills(job)
        if len(skills) < min_skills:
            continue
        pairs.append(
            TrainPair(
                profile=profile_text_from_skills(skills),
                job_text=job_text(job),
                job_uid=job.uid,
                skills=skills,
            )
        )
    return pairs


def build_eval_examples(jobs: list[JobListing], min_skills: int = MIN_SKILLS) -> list[dict]:
    """A retrieval eval you can run WITHOUT human labels.

    For each qualifying job we build a synthetic profile from its own skills
    and record the correct job uid. A good matcher, given that profile, should
    rank the source job near the top of all jobs. This is a sanity signal, not
    a substitute for gold labels: drop a hand-labeled file in later with the
    same shape ({"profile":..., "relevant_uids":[...]}) and reuse the metrics.
    """
    examples = []
    for job in jobs:
        skills = extract_job_skills(job)
        if len(skills) < min_skills:
            continue
        examples.append(
            {
                "profile": profile_text_from_skills(skills),
                "relevant_uids": [job.uid],
                "skills": skills,
            }
        )
    return examples


def load_graded_eval_examples(
    path: Path = GRADED_PATH, min_level: int = 70
) -> list[dict]:
    """Turn LLM graded profiles (scripts/enrich_jobs.py) into eval examples.

    A profile scored >= min_level is treated as "relevant" for its job, so the
    eval measures whether the matcher ranks the right job highly given a
    realistic (LLM-written) profile. Much harder — and more meaningful — than
    the self-retrieval weak eval, because these profiles paraphrase the job's
    needs instead of copying its exact skill strings. Same shape as
    build_eval_examples(), so evaluate.py consumes it unchanged.
    """
    if not path.exists():
        return []
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("match_level", 0) < min_level:
            continue
        examples.append(
            {
                "profile": rec["profile"],
                "relevant_uids": [rec["job_uid"]],
                "skills": rec.get("skills", []),
            }
        )
    return examples


def write_pairs(pairs: list[TrainPair], path: Path = PAIRS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def train_eval_split(items: list, ratio: float = 0.8, seed: int = 13) -> tuple[list, list]:
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * ratio)
    return shuffled[:cut], shuffled[cut:]


if __name__ == "__main__":
    jobs = load_jobs()
    pairs = build_weak_pairs(jobs)
    write_pairs(pairs)
    print(f"jobs loaded            -> {len(jobs)}")
    print(f"weak training pairs    -> {len(pairs)}  (>= {MIN_SKILLS} skills each)")
    print(f"written to             -> {PAIRS_PATH}")
    if pairs:
        ex = pairs[0]
        print("\nexample pair:")
        print("  profile :", ex.profile)
        print("  skills  :", ex.skills)
        print("  job_uid :", ex.job_uid)
