"""Fine-tune a bi-encoder matcher and evaluate it against the keyword baseline.

WHAT THIS DOES
    1. Loads the LLM graded profiles (scripts/enrich_jobs.py output).
    2. Splits JOBS (not profiles) into train/eval to avoid leakage.
    3. Fine-tunes a pretrained multilingual bi-encoder on the train jobs'
       high-fit (level>=90) profiles, using MultipleNegativesRankingLoss
       (in-batch negatives).
    4. Encodes all jobs and ranks them for each held-out eval profile,
       reporting Recall@k + MRR — directly comparable to the keyword baseline
       from `python -m src.matching.evaluate`.

WHY FINE-TUNE, NOT TRAIN FROM SCRATCH
    ~100 pairs can only *adapt* an encoder already trained on billions of
    tokens. paraphrase-multilingual-MiniLM-L12-v2 handles Turkish + English.

PREREQ (heavy; separate venv — torch has no Python 3.14 wheels)
    py -3.12 -m venv .venv-train
    .venv-train/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-train/Scripts/python -m pip install sentence-transformers

USAGE
    .venv-train/Scripts/python scripts/train_matcher.py --epochs 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.dataset import load_jobs, job_text, train_eval_split  # noqa: E402
from src.matching.evaluate import recall_at_k, reciprocal_rank  # noqa: E402

BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GRADED_PATH = Path("data/processed/graded_pairs.jsonl")
OUTPUT_DIR = Path("models/bi-encoder-v1")


def load_graded() -> list[dict]:
    if not GRADED_PATH.exists():
        print("No graded pairs. Run `python scripts/enrich_jobs.py` first.", file=sys.stderr)
        sys.exit(1)
    rows = []
    for line in GRADED_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def bi_encoder_metrics(model, eval_examples, jobs, k_values=(1, 5, 10)) -> dict:
    """Rank all jobs for each eval profile by cosine similarity of embeddings."""
    job_uids = [j.uid for j in jobs]
    job_emb = model.encode([job_text(j) for j in jobs], convert_to_tensor=True, normalize_embeddings=True)
    prof_emb = model.encode([ex["profile"] for ex in eval_examples], convert_to_tensor=True, normalize_embeddings=True)
    sims = prof_emb @ job_emb.T  # cosine (both normalized)

    recalls = {k: 0.0 for k in k_values}
    mrr = 0.0
    for i, ex in enumerate(eval_examples):
        order = sims[i].argsort(descending=True).tolist()
        ranked = [job_uids[j] for j in order]
        relevant = set(ex["relevant_uids"])
        for k in k_values:
            recalls[k] += recall_at_k(ranked, relevant, k)
        mrr += reciprocal_rank(ranked, relevant)

    n = len(eval_examples)
    m = {f"recall@{k}": round(recalls[k] / n, 4) for k in k_values}
    m["mrr"] = round(mrr / n, 4)
    m["n"] = n
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune + evaluate the bi-encoder matcher.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--output", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--pos-level", type=int, default=90, help="min match_level used as a positive")
    args = ap.parse_args()

    try:
        from sentence_transformers import SentenceTransformer, InputExample, losses
        from torch.utils.data import DataLoader
    except ImportError:
        print("Install into the training venv: pip install sentence-transformers torch",
              file=sys.stderr)
        sys.exit(1)

    jobs = load_jobs()
    graded = load_graded()

    # Split by JOB uid so eval profiles belong to jobs never seen in training.
    train_uids, eval_uids = train_eval_split([j.uid for j in jobs], ratio=0.8)
    train_uids, eval_uids = set(train_uids), set(eval_uids)
    job_by_uid = {j.uid: j for j in jobs}

    train_pos = [g for g in graded if g["job_uid"] in train_uids and g["match_level"] >= args.pos_level]
    eval_examples = [
        {"profile": g["profile"], "relevant_uids": [g["job_uid"]]}
        for g in graded
        if g["job_uid"] in eval_uids and g["match_level"] >= 70
    ]

    print(f"jobs {len(jobs)} | train jobs {len(train_uids)} | eval jobs {len(eval_uids)}")
    print(f"train positive pairs {len(train_pos)} | held-out eval profiles {len(eval_examples)}\n")

    train_examples = [
        InputExample(texts=[g["profile"], job_text(job_by_uid[g["job_uid"]])])
        for g in train_pos
    ]

    model = SentenceTransformer(args.base_model)

    print("== Held-out eval BEFORE fine-tuning (pretrained base model) ==")
    before = bi_encoder_metrics(model, eval_examples, jobs)
    for k, v in before.items():
        print(f"  {k:12s} {v}")

    loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    warmup = max(1, int(len(loader) * args.epochs * 0.1))
    print(f"\nFine-tuning: {args.epochs} epochs, batch {args.batch_size}...")
    model.fit(train_objectives=[(loader, loss)], epochs=args.epochs, warmup_steps=warmup, show_progress_bar=True)

    args.output.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))

    print("\n== Held-out eval AFTER fine-tuning ==")
    after = bi_encoder_metrics(model, eval_examples, jobs)
    for k, v in after.items():
        print(f"  {k:12s} {v}")

    print(
        f"\nCompare MRR — keyword baseline ~0.14 (graded eval, all jobs). "
        f"base bi-encoder {before['mrr']} -> fine-tuned {after['mrr']}."
    )
    print(f"saved model -> {args.output}")


if __name__ == "__main__":
    main()
