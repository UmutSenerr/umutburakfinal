"""Build a REAL-query eval/training set: LLM-judged (resume, job) relevance.

Real resumes (scripts/import_resumes.py) are the queries; a local LLM judges
their relevance to real jobs 0-100 — an independent label, much closer to a
true retrieval benchmark than the synthetic self-retrieval eval.

Pool per resume = bi-encoder top-K (hard candidates) + a few RANDOM jobs
(clear negatives). The random jobs matter: without them the pool is only what
the bi-encoder already liked, which (a) gives the bi-encoder a home-field
advantage in eval and (b) leaves training with no easy negatives. Mixing hard
+ easy negatives makes this a fair benchmark and better reranker-training data.

RESUMABLE: judgments are appended and resumes already judged are skipped, so a
multi-hour run over hundreds of resumes can be stopped and restarted safely
(e.g. if Ollama restarts). Each judge call retries on a transient error.

PREREQ: training venv (torch), models/bi-encoder-v1, Ollama running.

USAGE (in the training venv)
    .venv-train/Scripts/python scripts/judge_pairs.py --resumes 238 --topk 8 --random 4
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching.dataset import load_jobs, job_text  # noqa: E402
from src.matching.evaluate import recall_at_k, reciprocal_rank  # noqa: E402

RESUMES_PATH = Path("data/processed/resumes.jsonl")
JUDGED_PATH = Path("data/processed/judged_pairs.jsonl")
BI_DIR = Path("models/bi-encoder-v1")
OLLAMA_URL = "http://localhost:11434/api/chat"
JUDGE_MODEL = "qwen2.5-coder:3b"
RELEVANT_AT = 80

JUDGE_SYSTEM = (
    "You are a technical recruiter. Given a candidate resume and a job listing, "
    "rate how well the candidate fits the job from 0 to 100 (0 = unrelated, "
    "100 = ideal match). Judge on overlapping skills, seniority, and domain. "
    "Reply with JSON only."
)
SCORE_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def judged_resume_ids() -> set[str]:
    return {r["resume_id"] for r in load_jsonl(JUDGED_PATH)}


def judge(resume_text: str, job_txt: str, timeout: int, retries: int = 3) -> int:
    payload = {
        "model": JUDGE_MODEL, "stream": False, "format": SCORE_SCHEMA,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"RESUME:\n{resume_text[:1800]}\n\nJOB:\n{job_txt[:1200]}"},
        ],
    }
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            r.raise_for_status()
            score = json.loads(r.json()["message"]["content"]).get("score", 0)
            return max(0, min(100, int(score)))
        except Exception as exc:  # transient: Ollama reloading model, network blip
            last = exc
            time.sleep(3 * (attempt + 1))
    raise last


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM-judged real-resume eval/training set (resumable).")
    ap.add_argument("--resumes", type=int, default=238, help="max resumes to have judged in total")
    ap.add_argument("--topk", type=int, default=8, help="bi-encoder hard candidates per resume")
    ap.add_argument("--random", type=int, default=4, help="random easy-negative jobs per resume")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    try:
        requests.get("http://localhost:11434/api/tags", timeout=5).raise_for_status()
    except Exception:
        print("ERROR: Ollama not reachable. Run `ollama serve`.", file=sys.stderr)
        sys.exit(1)
    from sentence_transformers import SentenceTransformer

    jobs = load_jobs()
    job_by_uid = {j.uid: j for j in jobs}
    job_uids = [j.uid for j in jobs]
    all_resumes = load_jsonl(RESUMES_PATH)[: args.resumes]

    done = judged_resume_ids()
    todo = [r for r in all_resumes if r["resume_id"] not in done]
    print(f"jobs {len(jobs)} | resumes target {len(all_resumes)} | already judged {len(done)} "
          f"| to do {len(todo)}")
    print(f"pool per resume: {args.topk} hard + {args.random} random\n")

    bi = SentenceTransformer(str(BI_DIR))
    job_emb = bi.encode([job_text(j) for j in jobs], convert_to_tensor=True, normalize_embeddings=True)

    # --- Phase A: judge (resumable, append) ---
    with JUDGED_PATH.open("a", encoding="utf-8") as jf:
        for i, res in enumerate(todo, 1):
            q = bi.encode([res["text"]], convert_to_tensor=True, normalize_embeddings=True)
            order = (q @ job_emb.T)[0].argsort(descending=True).tolist()
            shortlist = [job_uids[k] for k in order[: args.topk]]
            rng = random.Random(hash(res["resume_id"]) & 0xFFFF)
            pool_set = set(shortlist)
            others = [u for u in job_uids if u not in pool_set]
            negs = rng.sample(others, min(args.random, len(others)))
            pool = shortlist + negs

            try:
                for uid in pool:
                    s = judge(res["text"], job_text(job_by_uid[uid]), args.timeout)
                    jf.write(json.dumps({"resume_id": res["resume_id"], "job_uid": uid,
                                         "score": s, "hard": uid in pool_set}, ensure_ascii=False) + "\n")
                jf.flush()
            except Exception as exc:
                print(f"\n  stopping at resume {res['resume_id']}: {type(exc).__name__}: {exc}\n"
                      f"  progress saved; re-run to resume.", file=sys.stderr)
                break

            if i % 10 == 0 or i == len(todo):
                print(f"  judged {i}/{len(todo)} this run ({res['resume_id']})")

    # --- Phase B: quick benchmark over ALL judged resumes ---
    judged = [j for j in load_jsonl(JUDGED_PATH) if j["job_uid"] in job_by_uid]
    by_resume: dict[str, list[dict]] = {}
    for j in judged:
        by_resume.setdefault(j["resume_id"], []).append(j)

    rid2text = {r["resume_id"]: r["text"] for r in all_resumes}
    ranklists, rels = [], []
    for rid, rows in by_resume.items():
        relevant = {r["job_uid"] for r in rows if r["score"] >= RELEVANT_AT}
        if not relevant or rid not in rid2text:
            continue
        pool = [r["job_uid"] for r in rows]
        qq = bi.encode([rid2text[rid]], convert_to_tensor=True, normalize_embeddings=True)
        pe = bi.encode([job_text(job_by_uid[u]) for u in pool], convert_to_tensor=True, normalize_embeddings=True)
        sims = (qq @ pe.T)[0].tolist()
        ranklists.append([u for _, u in sorted(zip(sims, pool), key=lambda x: x[0], reverse=True)])
        rels.append(relevant)

    print(f"\ntotal judged resumes: {len(by_resume)} | with >=1 relevant: {len(ranklists)}")
    print(f"judged pairs -> {JUDGED_PATH}")
    if ranklists:
        ks = (1, 3, 5); rec = {k: 0.0 for k in ks}; mrr = 0.0
        for r, rel in zip(ranklists, rels):
            for k in ks:
                rec[k] += recall_at_k(r, rel, k)
            mrr += reciprocal_rank(r, rel)
        n = len(ranklists)
        print("bi-encoder over full judged set:")
        for k in ks:
            print(f"  recall@{k}  {round(rec[k]/n,4)}")
        print(f"  mrr       {round(mrr/n,4)}  (n={n})")


if __name__ == "__main__":
    main()
