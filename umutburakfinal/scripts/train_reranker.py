"""Train a cross-encoder reranker and measure the retrieve -> rerank pipeline.

Roadmap Week 7. A bi-encoder retrieves candidates fast (embed once, cosine);
a cross-encoder then reads each (profile, job) pair jointly and scores it far
more accurately. The standard two-stage pipeline: bi-encoder top-K -> cross
-encoder re-scores those K.

The LLM graded profiles are ideal training data for this: match_level 90/50/20
become graded relevance targets, and random other jobs are clear negatives.

TRAIN/EVAL SPLIT matches train_matcher.py (same seed) so the held-out jobs are
the same 26 the bi-encoder never trained on — an honest end-to-end comparison.

PREREQ: the training venv from train_matcher.py (torch + sentence-transformers
+ datasets + accelerate) AND a trained bi-encoder at models/bi-encoder-v1.

USAGE
    .venv-train/Scripts/python scripts/train_reranker.py --epochs 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.dataset import load_jobs, job_text, train_eval_split  # noqa: E402
from src.matching.evaluate import recall_at_k, reciprocal_rank  # noqa: E402

BI_ENCODER_DIR = Path("models/bi-encoder-v1")
BASE_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"  # fast; content is English
GRADED_PATH = Path("data/processed/graded_pairs.jsonl")
OUTPUT_DIR = Path("models/cross-encoder-v1")
TOP_K = 20  # bi-encoder shortlist the reranker re-scores


def load_graded() -> list[dict]:
    rows = []
    for line in GRADED_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def rank_metrics(ranked_lists, relevants, k_values=(1, 5, 10)) -> dict:
    recalls = {k: 0.0 for k in k_values}
    mrr = 0.0
    for ranked, relevant in zip(ranked_lists, relevants):
        for k in k_values:
            recalls[k] += recall_at_k(ranked, relevant, k)
        mrr += reciprocal_rank(ranked, relevant)
    n = len(ranked_lists)
    m = {f"recall@{k}": round(recalls[k] / n, 4) for k in k_values}
    m["mrr"] = round(mrr / n, 4)
    m["n"] = n
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="Train + evaluate the cross-encoder reranker.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base-model", default=BASE_CROSS_ENCODER)
    ap.add_argument("--output", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--negatives", type=int, default=3, help="random negatives per profile")
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder, InputExample
        from torch.utils.data import DataLoader
    except ImportError:
        print("Run inside the training venv (see train_matcher.py prereqs).", file=sys.stderr)
        sys.exit(1)

    jobs = load_jobs()
    job_by_uid = {j.uid: j for j in jobs}
    graded = load_graded()

    train_uids, eval_uids = train_eval_split([j.uid for j in jobs], ratio=0.8)
    train_uids, eval_uids = set(train_uids), set(eval_uids)
    rng = random.Random(7)

    # --- build cross-encoder training pairs ---
    # own job -> label = match_level/100 (graded relevance); random jobs -> 0.0
    train_examples = []
    train_job_uids = list(train_uids)
    for g in graded:
        if g["job_uid"] not in train_uids:
            continue
        prof = g["profile"]
        train_examples.append(
            InputExample(texts=[prof, job_text(job_by_uid[g["job_uid"]])], label=g["match_level"] / 100.0)
        )
        for _ in range(args.negatives):
            neg = rng.choice(train_job_uids)
            if neg == g["job_uid"]:
                continue
            train_examples.append(InputExample(texts=[prof, job_text(job_by_uid[neg])], label=0.0))

    # --- held-out eval profiles (level>=70), same jobs the bi-encoder never saw ---
    eval_profiles = [
        {"profile": g["profile"], "relevant": {g["job_uid"]}}
        for g in graded
        if g["job_uid"] in eval_uids and g["match_level"] >= 70
    ]

    print(f"jobs {len(jobs)} | train jobs {len(train_uids)} | eval jobs {len(eval_uids)}")
    print(f"cross-encoder train pairs {len(train_examples)} | eval profiles {len(eval_profiles)}\n")

    # --- bi-encoder shortlist (stage 1) ---
    bi = SentenceTransformer(str(BI_ENCODER_DIR))
    job_uids = [j.uid for j in jobs]
    job_texts = [job_text(j) for j in jobs]
    job_emb = bi.encode(job_texts, convert_to_tensor=True, normalize_embeddings=True)

    def bi_shortlist(profile: str, k: int):
        q = bi.encode([profile], convert_to_tensor=True, normalize_embeddings=True)
        order = (q @ job_emb.T)[0].argsort(descending=True).tolist()
        return [job_uids[i] for i in order[:k]]

    bi_ranked = [bi_shortlist(ep["profile"], len(jobs)) for ep in eval_profiles]
    print("== Stage 1 only: bi-encoder ==")
    for k, v in rank_metrics(bi_ranked, [ep["relevant"] for ep in eval_profiles]).items():
        print(f"  {k:12s} {v}")

    # --- train cross-encoder (stage 2) ---
    print(f"\nTraining cross-encoder: {args.epochs} epochs, batch {args.batch_size}...")
    ce = CrossEncoder(args.base_model, num_labels=1)
    loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    warmup = max(1, int(len(loader) * args.epochs * 0.1))
    ce.fit(train_dataloader=loader, epochs=args.epochs, warmup_steps=warmup, show_progress_bar=True)
    args.output.mkdir(parents=True, exist_ok=True)
    ce.save(str(args.output))

    # --- rerank the bi-encoder top-K with the cross-encoder ---
    rerank_ranked = []
    for ep in eval_profiles:
        shortlist = bi_shortlist(ep["profile"], TOP_K)
        scores = ce.predict([[ep["profile"], job_text(job_by_uid[u])] for u in shortlist])
        reordered = [u for _, u in sorted(zip(scores, shortlist), key=lambda x: x[0], reverse=True)]
        rerank_ranked.append(reordered)

    print(f"\n== Stage 1 + 2: bi-encoder top-{TOP_K} -> cross-encoder rerank ==")
    rerank_metrics = rank_metrics(rerank_ranked, [ep["relevant"] for ep in eval_profiles])
    for k, v in rerank_metrics.items():
        print(f"  {k:12s} {v}")

    print(
        "\nProgression on the SAME held-out eval: "
        "keyword ~0.14 -> bi-encoder 0.21 -> +reranker "
        f"{rerank_metrics['mrr']} (MRR)."
    )
    print(f"saved reranker -> {args.output}")


if __name__ == "__main__":
    main()
