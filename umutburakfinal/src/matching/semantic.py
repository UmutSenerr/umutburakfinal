"""Bi-encoder (semantic) ranker — the trained model behind the live API.

This replaces keyword matching as the default ranker: it embeds the candidate
profile and every job with the fine-tuned bi-encoder (models/bi-encoder-v1) and
ranks by cosine similarity. On the real-resume eval it reached MRR ~0.72, well
above the keyword baseline (~0.14) and the (still experimental) reranker.

Heavy deps (torch, sentence-transformers) are imported lazily, and everything
is guarded so a caller can fall back to the keyword matcher when the model or
its deps aren't present (e.g. running the API on a Python without torch wheels).
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

from ..schema import JobListing
from .dataset import job_text
from .matcher import extract_job_skills, normalize_user_skills, MatchResult

MODEL_DIR = Path("models/bi-encoder-v1")
RERANK_DIR = Path("models/cross-encoder-real-v1")  # real-data reranker (MRR ~0.81)


@dataclass
class _State:
    model = None
    reranker = None
    job_uids: list[str] | None = None
    job_emb = None  # torch tensor, cached


_STATE = _State()


def is_available() -> bool:
    """True if the trained model dir exists and torch/sentence-transformers load."""
    if not MODEL_DIR.exists():
        return False
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def rerank_available() -> bool:
    return RERANK_DIR.exists() and is_available()


def _load_model():
    if _STATE.model is None:
        from sentence_transformers import SentenceTransformer
        _STATE.model = SentenceTransformer(str(MODEL_DIR))
    return _STATE.model


def _load_reranker():
    if _STATE.reranker is None:
        from sentence_transformers import CrossEncoder
        _STATE.reranker = CrossEncoder(str(RERANK_DIR))
    return _STATE.reranker


def warm_jobs(jobs: list[JobListing]) -> None:
    """Precompute + cache job embeddings once (call at API startup)."""
    model = _load_model()
    _STATE.job_uids = [j.uid for j in jobs]
    _STATE.job_emb = model.encode(
        [job_text(j) for j in jobs], convert_to_tensor=True, normalize_embeddings=True
    )


def profile_query(skills: list[str], summary: str = "", experience: list[str] | None = None) -> str:
    """Assemble the query text the bi-encoder scores against jobs."""
    parts = ["Beceriler: " + ", ".join(skills)] if skills else []
    if summary:
        parts.append(summary)
    if experience:
        parts.append(" ".join(experience))
    return "\n".join(parts) or " "


def _annotate(job: JobListing, score: float, user_skills: set[str]) -> MatchResult:
    job_skills = extract_job_skills(job)
    lower = {s.lower(): s for s in job_skills}
    matched = [lower[s] for s in lower if s in user_skills]
    missing = [lower[s] for s in lower if s not in user_skills]
    return MatchResult(job=job, score=score, matched_skills=matched, missing_skills=missing)


def rank(
    skills: list[str],
    jobs: list[JobListing],
    top_n: int = 20,
    summary: str = "",
    experience: list[str] | None = None,
    rerank: bool = True,
) -> list[MatchResult]:
    """Two-stage: bi-encoder retrieves a shortlist, cross-encoder reranks it.

    Falls back to bi-encoder-only ranking when the reranker isn't present.
    """
    import math

    model = _load_model()
    if _STATE.job_emb is None or _STATE.job_uids != [j.uid for j in jobs]:
        warm_jobs(jobs)

    query = profile_query(skills, summary, experience)
    q = model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
    sims = (q @ _STATE.job_emb.T)[0].tolist()
    user_skills = {s.lower() for s in normalize_user_skills(skills)}

    # Stage 1: bi-encoder shortlist (retrieve more than we show so the reranker has room)
    shortlist_n = max(top_n * 3, 30)
    stage1 = sorted(zip(sims, jobs), key=lambda x: x[0], reverse=True)[:shortlist_n]

    if rerank and rerank_available():
        ce = _load_reranker()
        cand = [job for _, job in stage1]
        ce_scores = ce.predict([[query, job_text(job)] for job in cand])
        reranked = sorted(zip(ce_scores, cand), key=lambda x: float(x[0]), reverse=True)[:top_n]
        # regression scores are unbounded; sigmoid to a friendly 0-1 for the UI
        return [_annotate(job, 1 / (1 + math.exp(-float(s))), user_skills) for s, job in reranked]

    # Stage 1 only
    return [_annotate(job, max(0.0, min(1.0, (sim + 1) / 2)), user_skills) for sim, job in stage1[:top_n]]
