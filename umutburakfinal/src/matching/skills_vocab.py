"""Skill vocabulary — hand-curated, optionally grounded in ESCO.

Each entry maps a canonical skill name to the surface forms matched
(case-insensitive) inside a job's free text. This is keyword matching, not
semantic matching (the bi-encoder handles the semantic side).

If data/processed/esco_skills.json exists (built by scripts/build_esco_vocab.py),
its validated ESCO aliases are merged into the surface forms at import, and the
ESCO title/URI is exposed via ESCO_META. ESCO covers traditional skills well
but misses much modern dev tooling (AWS, PyTorch, Kafka, ...) and fuzzy-matches
short terms, so only *relevance-validated* entries are grounded; the rest keep
their hand-written forms.
"""
from __future__ import annotations

import json
from pathlib import Path

_HAND_VOCAB: dict[str, list[str]] = {
    "Python": ["python"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", ".net", "dotnet"],
    "Go": ["golang", " go "],
    "Rust": ["rust"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "SQL": ["sql"],
    "React": ["react", "react.js", "reactjs"],
    "Vue": ["vue", "vue.js"],
    "Angular": ["angular"],
    "Node.js": ["node.js", "nodejs", "node"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring": ["spring boot", "spring"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "continuous integration", "continuous deployment"],
    "Git": ["git"],
    "Linux": ["linux"],
    "REST": ["rest api", "restful", "rest"],
    "GraphQL": ["graphql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Kafka": ["kafka"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Testing": ["unit test", "unit tests", "unit testing", "pytest", "jest", "test automation"],
    "Agile": ["agile", "scrum"],
    "Microservices": ["microservice", "microservices"],
    "HTML": ["html"],
    "CSS": ["css"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
}

_ESCO_PATH = Path("data/processed/esco_skills.json")

# ESCO metadata per skill (title + stable URI) when grounded; else empty.
ESCO_META: dict[str, dict] = {}


def _build_vocab() -> dict[str, list[str]]:
    """Merge ESCO-validated aliases into the hand vocab where available."""
    vocab = {k: list(v) for k, v in _HAND_VOCAB.items()}
    if not _ESCO_PATH.exists():
        return vocab
    try:
        esco = json.loads(_ESCO_PATH.read_text(encoding="utf-8"))
    except Exception:
        return vocab
    for canonical, info in esco.items():
        forms = vocab.setdefault(canonical, [])
        for alias in info.get("aliases", []):
            if alias not in forms:
                forms.append(alias)
        ESCO_META[canonical] = {"esco_title": info.get("esco_title", ""),
                                "esco_uri": info.get("esco_uri", "")}
    return vocab


SKILLS_VOCAB: dict[str, list[str]] = _build_vocab()
