"""NER-based skill extraction (roadmap Week 5).

Replaces the 49-word substring dictionary (skills_vocab) with a real named
-entity model that reads job/resume text and tags skill spans — including
skills the dictionary never listed. Model: a BERT fine-tuned on LinkedIn skill
recognition (entity groups TECHNOLOGY / TECHNICAL / SOFT / BUS); we keep the
technical ones.

Heavy deps (torch, transformers) are imported lazily and guarded, so callers
can fall back to the dictionary extractor when the model/deps aren't present.
Extraction over the whole corpus is slow on CPU, so scripts/extract_skills_ner.py
caches results to data/processed/job_skills_ner.json for the API to load.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MODEL_ID = "algiraldohe/lm-ner-linkedin-skills-recognition"
# The model's entity groups; keep the ones that denote concrete tech skills.
KEEP_GROUPS = {"TECHNOLOGY", "TECHNICAL"}
MAX_CHARS = 2000  # BERT input cap; job descriptions are trimmed


@dataclass
class _State:
    pipe = None


_STATE = _State()


def is_available() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _load():
    if _STATE.pipe is None:
        from transformers import pipeline
        _STATE.pipe = pipeline(
            "token-classification", model=MODEL_ID, aggregation_strategy="simple"
        )
    return _STATE.pipe


def _clean(word: str) -> str:
    w = re.sub(r"\s+", " ", word).strip(" .,:;()[]").strip()
    return w


def extract_skills(text: str, min_score: float = 0.6) -> list[str]:
    """Return de-duplicated technical skill spans found in the text."""
    if not text:
        return []
    pipe = _load()
    out, seen = [], set()
    for ent in pipe(text[:MAX_CHARS]):
        if ent.get("entity_group") not in KEEP_GROUPS:
            continue
        if float(ent.get("score", 0)) < min_score:
            continue
        skill = _clean(ent["word"])
        key = skill.lower()
        if len(skill) < 2 or key in seen:
            continue
        seen.add(key)
        out.append(skill)
    return out
