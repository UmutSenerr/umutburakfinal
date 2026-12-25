"""Ground the skill vocabulary in ESCO (roadmap Week 2/5 — skill taxonomy).

The hand-written src/matching/skills_vocab.py is a starting point. ESCO (the
EU's multilingual skills/occupations taxonomy) is the standard reference. This
script maps each of our skills to its canonical ESCO concept — official title,
stable URI, and alternative labels (aliases) — and caches the result to
data/processed/esco_skills.json.

Why cache offline: ESCO is a free public API but we don't want a network call
per skill at request time. This fetches once; skills_vocab.py then loads the
cache and merges the ESCO aliases into its surface forms, and the URIs give the
project a standards-based, citable skill taxonomy.

USAGE
    python scripts/build_esco_vocab.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.skills_vocab import SKILLS_VOCAB  # noqa: E402

SEARCH_URL = "https://ec.europa.eu/esco/api/search"
RESOURCE_URL = "https://ec.europa.eu/esco/api/resource/skill"
OUT_PATH = Path("data/processed/esco_skills.json")
HEADERS = {"User-Agent": "cv-matcher/0.1 (research project)"}

# Keep aliases that are safe as substring surface forms: short, lowercase-able,
# not pure numbers, no weird punctuation. Filters ESCO noise like "Python3000".
_CLEAN = re.compile(r"^[a-z0-9][a-z0-9 .+#/-]{1,24}$")


def clean_aliases(labels: list[str], canonical: str) -> list[str]:
    out = []
    for lab in labels:
        low = lab.strip().lower()
        if not low or low == canonical.lower():
            continue
        if low.isdigit():
            continue
        if _CLEAN.match(low):
            out.append(low)
    # de-dupe, keep a handful
    seen, keep = set(), []
    for a in out:
        if a not in seen:
            seen.add(a)
            keep.append(a)
    return keep[:6]


def is_relevant(skill: str, title: str, aliases: list[str]) -> bool:
    """ESCO fuzzy-matches short terms to unrelated concepts (Azure->'SQL Server',
    Redis->'redistribute wagered money'). Accept a match only if the skill term
    actually appears in the ESCO title or one of its aliases."""
    s = skill.lower()
    if s in title.lower():
        return True
    return any(s in a or a in s for a in aliases)


def lookup(skill: str) -> dict | None:
    try:
        r = requests.get(SEARCH_URL, params={"text": skill, "language": "en",
                         "type": "skill", "limit": 1}, headers=HEADERS, timeout=20)
        r.raise_for_status()
        results = r.json().get("_embedded", {}).get("results", [])
        if not results:
            return None
        top = results[0]
        uri = top["uri"]
        r2 = requests.get(RESOURCE_URL, params={"uri": uri, "language": "en"},
                          headers=HEADERS, timeout=20)
        r2.raise_for_status()
        alt = r2.json().get("alternativeLabel", {}).get("en", [])
        title = top.get("title", "")
        aliases = clean_aliases(alt, skill)
        if not is_relevant(skill, title, aliases):
            return None  # reject a false fuzzy match
        return {"esco_title": title, "esco_uri": uri, "aliases": aliases}
    except Exception as exc:
        print(f"  [warn] {skill}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    skills = list(SKILLS_VOCAB.keys())
    print(f"grounding {len(skills)} skills against ESCO...\n")
    matched = 0
    for i, skill in enumerate(skills, 1):
        info = lookup(skill)
        if info:
            out[skill] = info
            matched += 1
            print(f"  [{i}/{len(skills)}] {skill:16s} -> {info['esco_title'][:40]} "
                  f"(+{len(info['aliases'])} alias)")
        else:
            print(f"  [{i}/{len(skills)}] {skill:16s} -> (no ESCO match)")
        time.sleep(0.3)  # be polite to the public API

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ngrounded {matched}/{len(skills)} skills -> {OUT_PATH}")


if __name__ == "__main__":
    main()
