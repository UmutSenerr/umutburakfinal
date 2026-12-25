"""Adapter around the thesis models (models/kayitli_modeller).

`cv_evaluator.CVEvaluator` is the module exported from the training notebook
and is kept unchanged; this file only loads it once and shapes its output for
the API. The headline score is exactly the evaluator's own `final_score`:
50% learned matcher (XGBoost + Siamese MLP), 30% semantic similarity, 20%
skill coverage.
"""
from __future__ import annotations

import threading
from pathlib import Path

MODEL_DIR = Path("models/kayitli_modeller")
MIN_ROLE_CONFIDENCE = 40.0   # below this the role guess is reported as uncertain

_evaluator = None
_error = ""
_lock = threading.Lock()


def get_evaluator():
    """Load on first use; returns None (and remembers why) if it can't load."""
    global _evaluator, _error
    with _lock:
        if _evaluator is None and not _error:
            try:
                from .cv_evaluator import CVEvaluator
                _evaluator = CVEvaluator(str(MODEL_DIR))
            except Exception as exc:
                _error = f"{type(exc).__name__}: {exc}"
                print(f"trained models unavailable: {_error}")
        return _evaluator


def predict_roles(cv_text: str) -> dict | None:
    evaluator = get_evaluator()
    if evaluator is None:
        return None
    top = evaluator.predict_role(cv_text, top_k=3)
    return {
        "top": [{"role": name, "probability": p} for name, p in top],
        "confident": top[0][1] >= MIN_ROLE_CONFIDENCE,
    }


def score_match(cv_text: str, job_text: str) -> dict | None:
    evaluator = get_evaluator()
    if evaluator is None:
        return None
    r = evaluator.evaluate(cv_text, job_text)
    return {
        "score": r["final_score"],
        "parts": {
            "learned": r["learned_ml_score"],
            "semantic": r["semantic_score"],
            "skills": r["skill_score"],
        },
        "matched_skills": r["matched_skills"],
        "missing_skills": r["missing_skills"],
    }
