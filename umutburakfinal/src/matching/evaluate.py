"""Retrieval metrics for the matcher (roadmap Week 3-4 baseline metrics).

The point of this module: never ship a "smarter" model without a number that
says it beats the keyword baseline. It defines a source-agnostic ranking
interface and two standard retrieval metrics, then scores whatever ranker you
hand it — the current keyword matcher today, a fine-tuned bi-encoder later —
on the same eval examples.

An eval example is {"profile": str, "relevant_uids": [str, ...]}. Build them
weakly with dataset.build_eval_examples() now; replace with a hand-labeled
file of the same shape when you have one.
"""
from __future__ import annotations

from typing import Callable, Protocol

from ..schema import JobListing
from .matcher import match_jobs, normalize_user_skills

# A ranker takes a profile string + the job pool, returns job uids best-first.
Ranker = Callable[[str, list[JobListing]], list[str]]


def keyword_baseline_ranker(profile: str, jobs: list[JobListing]) -> list[str]:
    """Baseline: pull skills out of the profile text, run the keyword matcher."""
    # profile text looks like "Beceriler: Python, React, ..."
    raw = profile.split(":", 1)[-1]
    skills = [s.strip() for s in raw.split(",") if s.strip()]
    results = match_jobs(skills, jobs, top_n=len(jobs))
    return [r.job.uid for r in results]


def recall_at_k(ranked_uids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for uid in ranked_uids[:k] if uid in relevant)
    return hits / len(relevant)


def reciprocal_rank(ranked_uids: list[str], relevant: set[str]) -> float:
    for i, uid in enumerate(ranked_uids, start=1):
        if uid in relevant:
            return 1.0 / i
    return 0.0


def evaluate(
    ranker: Ranker,
    eval_examples: list[dict],
    jobs: list[JobListing],
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Return averaged Recall@k for each k plus MRR over all examples."""
    if not eval_examples:
        return {"n": 0}

    recalls = {k: 0.0 for k in k_values}
    mrr = 0.0
    for ex in eval_examples:
        relevant = set(ex["relevant_uids"])
        ranked = ranker(ex["profile"], jobs)
        for k in k_values:
            recalls[k] += recall_at_k(ranked, relevant, k)
        mrr += reciprocal_rank(ranked, relevant)

    n = len(eval_examples)
    metrics = {f"recall@{k}": round(recalls[k] / n, 4) for k in k_values}
    metrics["mrr"] = round(mrr / n, 4)
    metrics["n"] = n
    return metrics


def _print_metrics(title: str, metrics: dict) -> None:
    print(title)
    for key, val in metrics.items():
        print(f"  {key:12s} {val}")


if __name__ == "__main__":
    from .dataset import (
        load_jobs,
        build_eval_examples,
        load_graded_eval_examples,
        train_eval_split,
    )

    jobs = load_jobs()

    # 1) Weak "self-retrieval" eval — easy: profile is built from the job's own skills.
    weak = build_eval_examples(jobs)
    _, weak_split = train_eval_split(weak)
    _print_metrics(
        "Baseline (keyword) — WEAK self-retrieval eval:",
        evaluate(keyword_baseline_ranker, weak_split, jobs),
    )

    # 2) Graded eval — hard: LLM-written profiles that paraphrase the job's needs.
    graded = load_graded_eval_examples(min_level=70)
    print()
    if graded:
        _print_metrics(
            f"Baseline (keyword) — GRADED LLM eval (n={len(graded)}, level>=70):",
            evaluate(keyword_baseline_ranker, graded, jobs),
        )
        print(
            "\nThe gap between the two is the headroom a trained bi-encoder can win: "
            "weak labels are trivial for keyword matching, graded ones are not."
        )
    else:
        print("No graded eval set yet. Run `python scripts/enrich_jobs.py` first.")
