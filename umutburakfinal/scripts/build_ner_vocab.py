"""Expand the selectable skill vocabulary with NER-discovered skills (Week 5).

The chip picker was limited to the 49 hand-written skills. NER (job_skills_ner
.json) surfaced ~1458 skills outside that vocab. This script keeps the ones
that are (a) frequent enough to matter and (b) concrete (not vague terms like
"software"/"ai"), normalizes their display form, and writes them to
data/processed/ner_skill_vocab.json. The /skills API merges these into the
picker so users can select real skills the dictionary never had.

USAGE
    python scripts/build_ner_vocab.py --min-freq 5
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.skills_vocab import SKILLS_VOCAB  # noqa: E402

CACHE = Path("data/processed/job_skills_ner.json")
OUT = Path("data/processed/ner_skill_vocab.json")

# Vague / non-skill spans the LinkedIn model emits — never add these as chips.
STOP = {
    "software", "ai", "hardware", "tests", "programming", "reporting",
    "optimization", "interfaces", "mac", "specifications", "digital transformation",
    "enablement", "technical direction", "software development", "data infrastructure",
    "databases", "quality assurance", "scalability", "user experience", "integration",
    "api", "pipelines", "technology solutions", "programming languages", "web pages",
    "technology", "development", "solutions", "systems", "tools", "applications",
    "infrastructure", "services", "design", "architecture", "operations", "code",
    "data", "cloud", "web", "mobile", "frameworks", "libraries", "platforms",
    "specification", "documentation", "communication", "collaboration", "management",
    "computing", "maintainability", "test", "modeling", "routing", "computer science",
    "specifications", "reliability", "performance", "scaling", "processes",
}

# Display normalization: acronyms + brand casing (single tokens).
ACRONYMS = {"ux": "UX", "ui": "UI", "ios": "iOS", "saas": "SaaS", "ci": "CI",
            "cd": "CD", "qa": "QA", "sql": "SQL", "aws": "AWS", "gcp": "GCP",
            "seo": "SEO", "api": "API", "sdk": "SDK", "iot": "IoT", "crm": "CRM",
            "devops": "DevOps", "gitlab": "GitLab", "github": "GitHub", "npm": "npm"}


def display(skill: str) -> str:
    low = skill.lower()
    if low in ACRONYMS:
        return ACRONYMS[low]
    # title-case words, keep known acronyms inside multi-word terms
    return " ".join(ACRONYMS.get(w, w.capitalize()) for w in low.split())


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NER-derived chip vocabulary.")
    ap.add_argument("--min-freq", type=int, default=5, help="min jobs a skill must appear in")
    ap.add_argument("--max-len", type=int, default=24, help="max chars for a chip label")
    args = ap.parse_args()

    have = {k.lower() for k in SKILLS_VOCAB}
    for forms in SKILLS_VOCAB.values():
        have.update(f.lower() for f in forms)

    ner = json.loads(CACHE.read_text(encoding="utf-8"))
    freq = collections.Counter()
    for skills in ner.values():
        for s in {x.lower() for x in skills}:
            freq[s] += 1

    kept = {}
    for skill, c in freq.most_common():
        if c < args.min_freq:
            break
        if skill in have or skill in STOP:
            continue
        if len(skill) < 2 or len(skill) > args.max_len:
            continue
        if skill.isdigit():
            continue
        kept[display(skill)] = c

    OUT.write_text(json.dumps(sorted(kept), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"NER'den eklenen beceri ({len(kept)}) -> {OUT}\n")
    for name, c in sorted(kept.items(), key=lambda kv: -kv[1]):
        print(f"  {c:3d}  {name}")


if __name__ == "__main__":
    main()
