"""Retrain the cross-encoder on REAL resume judgments (fixes the overfit).

The synthetic-trained reranker HURT ranking on real resumes (MRR 0.58 -> 0.48)
because it only ever saw short "Beceriler: X, Y" profiles, not real resume
prose. Here we train it on the LLM-judged (real_resume, job, score) pairs from
scripts/judge_pairs.py instead — matching the real query distribution.

The judged pairs are the bi-encoder's top-K per resume, so the low-scored ones
are *hard negatives* (similar but not a real match) — exactly what a reranker
needs. Labels are the judge score / 100 (graded regression target).

Leakage guard: split by RESUME id, so eval resumes never appear in training.

Eval: for each held-out resume, its judged jobs form the pool (ground-truth
relevance = score >= 80). We rank that pool by (a) bi-encoder cosine and
(b) the newly trained cross-encoder, and compare — the same comparison that
exposed the overfit, now on held-out real resumes.

PREREQ: training venv + models/bi-encoder-v1 + data/processed/{resumes,
judged_pairs}.jsonl.

USAGE
    .venv-train/Scripts/python scripts/train_reranker_real.py --epochs 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.dataset import load_jobs, job_text, train_eval_split  # noqa: E402
from src.matching.evaluate import recall_at_k, reciprocal_rank  # noqa: E402

RESUMES_PATH = Path("data/processed/resumes.jsonl")
JUDGED_PATH = Path("data/processed/judged_pairs.jsonl")
BI_DIR = Path("models/bi-encoder-v1")
BASE_CE = "cross-encoder/ms-marco-MiniLM-L6-v2"
OUTPUT_DIR = Path("models/cross-encoder-real-v1")
RELEVANT_AT = 80  # judge score that counts as a true match


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrain reranker on real resume judgments.")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer, CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    jobs = load_jobs()
    job_by_uid = {j.uid: j for j in jobs}
    resume_text = {r["resume_id"]: r["text"] for r in load_jsonl(RESUMES_PATH)}
    judged = [j for j in load_jsonl(JUDGED_PATH) if j["job_uid"] in job_by_uid
              and j["resume_id"] in resume_text]

    resume_ids = sorted({j["resume_id"] for j in judged})
    train_ids, eval_ids = train_eval_split(resume_ids, ratio=0.65, seed=5)
    train_ids, eval_ids = set(train_ids), set(eval_ids)

    # group judged rows by resume
    by_resume: dict[str, list[dict]] = {}
    for j in judged:
        by_resume.setdefault(j["resume_id"], []).append(j)

    train_examples = [
        InputExample(texts=[resume_text[j["resume_id"]], job_text(job_by_uid[j["job_uid"]])],
                     label=j["score"] / 100.0)
        for j in judged if j["resume_id"] in train_ids
    ]
    eval_resumes = [rid for rid in eval_ids
                    if any(r["score"] >= RELEVANT_AT for r in by_resume.get(rid, []))]

    print(f"resumes judged {len(resume_ids)} | train {len(train_ids)} | eval-with-positive {len(eval_resumes)}")
    print(f"cross-encoder train pairs {len(train_examples)}\n")
    if not eval_resumes:
        print("No eval resume has a positive; run judge_pairs.py on more resumes.", file=sys.stderr)
        sys.exit(1)

    bi = SentenceTransformer(str(BI_DIR))

    def eval_stage(scorer_name, score_fn):
        bi_lists, rr_lists, rels = [], [], []
        for rid in eval_resumes:
            rows = by_resume[rid]
            pool = [r["job_uid"] for r in rows]
            relevant = {r["job_uid"] for r in rows if r["score"] >= RELEVANT_AT}
            # bi-encoder order over the pool
            rt = resume_text[rid]
            q = bi.encode([rt], convert_to_tensor=True, normalize_embeddings=True)
            pe = bi.encode([job_text(job_by_uid[u]) for u in pool], convert_to_tensor=True, normalize_embeddings=True)
            sims = (q @ pe.T)[0].tolist()
            bi_order = [u for _, u in sorted(zip(sims, pool), key=lambda x: x[0], reverse=True)]
            bi_lists.append(bi_order)
            rels.append(relevant)
            # reranker order over the same pool
            cs = score_fn(rt, pool)
            rr_lists.append([u for _, u in sorted(zip(cs, pool), key=lambda x: x[0], reverse=True)])
        return bi_lists, rr_lists, rels

    def metrics(lists, rels):
        ks = (1, 3, 5)
        rec = {k: 0.0 for k in ks}; mrr = 0.0
        for ranked, rel in zip(lists, rels):
            for k in ks:
                rec[k] += recall_at_k(ranked, rel, k)
            mrr += reciprocal_rank(ranked, rel)
        n = len(lists)
        m = {f"recall@{k}": round(rec[k] / n, 4) for k in ks}; m["mrr"] = round(mrr / n, 4); m["n"] = n
        return m

    # --- train the reranker on real judgments ---
    print(f"Training cross-encoder on real judgments: {args.epochs} epochs...")
    ce = CrossEncoder(BASE_CE, num_labels=1)
    loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    ce.fit(train_dataloader=loader, epochs=args.epochs,
           warmup_steps=max(1, int(len(loader) * args.epochs * 0.1)), show_progress_bar=True)
    args.output.mkdir(parents=True, exist_ok=True)
    ce.save(str(args.output))

    def ce_score(rt, pool):
        return ce.predict([[rt, job_text(job_by_uid[u])] for u in pool])

    bi_lists, rr_lists, rels = eval_stage("real-ce", ce_score)
    print("\n== Held-out REAL resumes: bi-encoder order ==")
    for k, v in metrics(bi_lists, rels).items():
        print(f"  {k:10s} {v}")
    print("== + cross-encoder trained on REAL judgments ==")
    rr = metrics(rr_lists, rels)
    for k, v in rr.items():
        print(f"  {k:10s} {v}")

    print(
        "\nRecall the synthetic-trained reranker on real resumes: MRR ~0.48 (worse "
        f"than bi-encoder). Real-trained reranker here: MRR {rr['mrr']}."
    )
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
