"""A/B compare bi-encoder base models on the real-CV eval (report table).

Ranks each candidate embedding model on the SAME held-out benchmark used
throughout the project: LLM-judged (resume, job) pairs (data/processed/
judged_pairs.jsonl). For every resume with >=1 strong match (judge score >= 80),
its judged jobs form the pool (hard bi-encoder candidates + random negatives);
we rank that pool by each model's cosine similarity and average Recall@k / MRR.

Includes our fine-tuned model (models/bi-encoder-v1) so the table shows both
"which base model is best" and "how much fine-tuning added".

e5 models need "query:"/"passage:" prefixes; handled per-model.

PREREQ: training venv (torch/sentence-transformers) + judged_pairs.jsonl.

USAGE
    .venv-train/Scripts/python scripts/compare_encoders.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.dataset import load_jobs, job_text  # noqa: E402
from src.matching.evaluate import recall_at_k, reciprocal_rank  # noqa: E402

RESUMES_PATH = Path("data/processed/resumes.jsonl")
JUDGED_PATH = Path("data/processed/judged_pairs.jsonl")
RELEVANT_AT = 80

# (label, model_id_or_path, needs_e5_prefix)
CANDIDATES = [
    ("MiniLM-L6 (EN)",           "sentence-transformers/all-MiniLM-L6-v2", False),
    ("mpnet-base (EN)",          "sentence-transformers/all-mpnet-base-v2", False),
    ("MiniLM-L12 (çok dilli)",   "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", False),
    ("mpnet-base (çok dilli)",   "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", False),
    ("multilingual-e5-base",     "intfloat/multilingual-e5-base", True),
    ("BİZİM fine-tuned",         "models/bi-encoder-v1", False),
]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_eval(jobs):
    job_by_uid = {j.uid: j for j in jobs}
    rid2text = {r["resume_id"]: r["text"] for r in load_jsonl(RESUMES_PATH)}
    by_resume: dict[str, list[dict]] = {}
    for j in load_jsonl(JUDGED_PATH):
        if j["job_uid"] in job_by_uid and j["resume_id"] in rid2text:
            by_resume.setdefault(j["resume_id"], []).append(j)
    examples = []
    for rid, rows in by_resume.items():
        relevant = {r["job_uid"] for r in rows if r["score"] >= RELEVANT_AT}
        if not relevant:
            continue
        examples.append({
            "resume": rid2text[rid],
            "pool": [r["job_uid"] for r in rows],
            "relevant": relevant,
        })
    return examples, job_by_uid


def evaluate_model(model, examples, job_by_uid, e5: bool, ks=(1, 3, 5)) -> dict:
    qp = "query: " if e5 else ""
    pp = "passage: " if e5 else ""
    rec = {k: 0.0 for k in ks}
    mrr = 0.0
    for ex in examples:
        pool = ex["pool"]
        q = model.encode([qp + ex["resume"]], convert_to_tensor=True, normalize_embeddings=True)
        pe = model.encode([pp + job_text(job_by_uid[u]) for u in pool],
                          convert_to_tensor=True, normalize_embeddings=True)
        sims = (q @ pe.T)[0].tolist()
        ranked = [u for _, u in sorted(zip(sims, pool), key=lambda x: x[0], reverse=True)]
        for k in ks:
            rec[k] += recall_at_k(ranked, ex["relevant"], k)
        mrr += reciprocal_rank(ranked, ex["relevant"])
    n = len(examples)
    return {**{f"R@{k}": rec[k] / n for k in ks}, "MRR": mrr / n}


def main() -> None:
    from sentence_transformers import SentenceTransformer

    jobs = load_jobs()
    examples, job_by_uid = build_eval(jobs)
    print(f"eval: {len(examples)} gerçek CV (>=1 güçlü eşleşme), aynı judged havuz\n")

    rows = []
    for label, model_id, e5 in CANDIDATES:
        try:
            print(f"  yükleniyor: {label} ...", flush=True)
            m = SentenceTransformer(model_id)
            metrics = evaluate_model(m, examples, job_by_uid, e5)
            rows.append((label, metrics))
            del m
        except Exception as exc:
            print(f"  [atlandı] {label}: {type(exc).__name__}: {exc}", file=sys.stderr)

    print("\n" + "=" * 62)
    print(f"{'Model':<26}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>8}")
    print("-" * 62)
    for label, m in sorted(rows, key=lambda r: r[1]["MRR"], reverse=True):
        print(f"{label:<26}{m['R@1']:>8.3f}{m['R@3']:>8.3f}{m['R@5']:>8.3f}{m['MRR']:>8.3f}")
    print("=" * 62)
    print("(gerçek-CV eval, judged havuz, skor>=80 = ilgili; en yüksek MRR üstte)")


if __name__ == "__main__":
    main()
