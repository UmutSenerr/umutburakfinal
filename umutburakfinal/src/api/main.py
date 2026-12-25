"""CV Matcher API: analyze a CV, score it against a job, correct it, export it.

Stateless on purpose: nothing about the candidate is written to disk. The
client keeps the CV text and sends it back with each request.
"""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

# Load .env (OPENROUTER_API_KEY, OPENROUTER_MODEL, ...) before any module that
# reads those vars at import time. Safe no-op if python-dotenv isn't installed.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..parsing.analyzer import analyze
from ..parsing.cv_parser import UnsupportedFile, extract_text, parse_cv
from ..parsing.document import blocks_to_dicts, to_blocks
from ..matching.matcher import match_jobs
from ..matching import semantic, trained
from ..cv.generator import CandidateProfile
from ..cv.llm_generator import generate_cv_llm
from ..cv import advisor, improver
from ..cv.export import to_docx
from ..schema import JobListing

PROCESSED_PATH = Path("data/processed/jobs.jsonl")

# Prefer the trained bi-encoder; fall back to keyword matching if torch/model
# aren't available (e.g. API running on a Python without torch wheels).
USE_SEMANTIC = semantic.is_available()

def _warm() -> None:
    trained.get_evaluator()
    if USE_SEMANTIC:
        semantic.warm_jobs(load_jobs())


@asynccontextmanager
async def _lifespan(_: FastAPI):
    # Load models in the background so the page opens immediately.
    threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(title="CV Matcher API", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_jobs() -> list[JobListing]:
    if not PROCESSED_PATH.exists():
        return []
    jobs = []
    for line in PROCESSED_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        record.pop("uid", None)
        jobs.append(JobListing(**record))
    return jobs


Engine = Literal["local", "cloud"]    # "cloud" sends the text to OpenRouter; never the default


class MatchRequest(BaseModel):
    skills: list[str]
    top_n: int = 20
    summary: str = ""              # richer query text helps the reranker
    experience: list[str] = []


class MatchedJob(BaseModel):
    job_id: str
    title: str
    company_name: str
    location: str
    url: str
    score: float
    matched_skills: list[str]
    missing_skills: list[str]


class ProfileIn(BaseModel):
    full_name: str
    email: str = ""
    summary: str = ""
    education: str = ""
    skills: list[str] = []
    experience: list[str] = []


class GenerateCvRequest(BaseModel):
    profile: ProfileIn
    job_id: str
    engine: Engine = "local"


@app.get("/jobs")
def list_jobs():
    jobs = load_jobs()
    return [
        {
            "job_id": j.uid,
            "title": j.title,
            "company_name": j.company_name,
            "location": j.location,
            "category": j.category,
            "url": j.url,
        }
        for j in jobs
    ]


_NER_VOCAB_PATH = Path("data/processed/ner_skill_vocab.json")


@app.get("/skills")
def skills():
    """Selectable skill vocabulary: hand-curated dictionary + NER-discovered skills."""
    from ..matching.skills_vocab import SKILLS_VOCAB
    names = set(SKILLS_VOCAB.keys())
    if _NER_VOCAB_PATH.exists():
        try:
            names.update(json.loads(_NER_VOCAB_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return {"skills": sorted(names)}


@app.get("/ranker")
def ranker():
    if not USE_SEMANTIC:
        return {"ranker": "keyword"}
    return {"ranker": "bi-encoder + cross-encoder" if semantic.rerank_available() else "bi-encoder"}


@app.post("/match", response_model=list[MatchedJob])
def match(req: MatchRequest):
    jobs = load_jobs()
    if USE_SEMANTIC:
        results = semantic.rank(
            req.skills, jobs, top_n=req.top_n,
            summary=req.summary, experience=req.experience,
        )
    else:
        results = match_jobs(req.skills, jobs, top_n=req.top_n)
    return [
        MatchedJob(
            job_id=r.job.uid,
            title=r.job.title,
            company_name=r.job.company_name,
            location=r.job.location,
            url=r.job.url,
            score=round(r.score, 3),
            matched_skills=r.matched_skills,
            missing_skills=r.missing_skills,
        )
        for r in results
    ]


@app.post("/generate-cv")
def generate(req: GenerateCvRequest):
    jobs = load_jobs()
    job = next((j for j in jobs if j.uid == req.job_id), None)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    profile = CandidateProfile(
        full_name=req.profile.full_name,
        email=req.profile.email,
        summary=req.profile.summary,
        education=req.profile.education,
        skills=req.profile.skills,
        experience=req.profile.experience,
    )
    cv_text, mode = generate_cv_llm(profile, job, engine=req.engine)
    return {"cv_text": cv_text, "mode": mode}


MAX_TEXT = 40_000   # characters; far above any real CV or job ad


def _resolve_job(job_id: str, job_text: str) -> tuple[str, str]:
    """(title, text) of the job to compare with; ('', '') when none was given."""
    if not job_id:
        return "", job_text.strip()
    job = next((j for j in load_jobs() if j.uid == job_id), None)
    if job is None:
        raise HTTPException(status_code=404, detail="İlan bulunamadı.")
    return job.title, " ".join([job.title, job.description_text, " ".join(job.tags), " ".join(job.must_have)])


def _full_analysis(text: str, meta: dict, job_id: str, job_text: str) -> dict:
    title, job_text = _resolve_job(job_id, job_text)
    cv = parse_cv(text, meta)
    readable = not cv.notes
    report = analyze(cv, job_text, title)
    return {
        "parsed": cv.to_dict(),
        "blocks": blocks_to_dicts(to_blocks(cv.text)),
        "roles": trained.predict_roles(cv.text) if readable else None,
        "match": trained.score_match(cv.text, job_text) if readable and job_text else None,
        "ats": {"score": report["ats_score"], "checks": report["checks"]},
        "job_title": title,
    }


@app.get("/status")
def status():
    return {"engines": {e: improver.provider_status(e) for e in ("local", "cloud")}, "jobs": len(load_jobs())}


@app.post("/analyze-cv")
def analyze_cv(
    file: UploadFile = File(...),
    job_id: str = Form(""),
    job_text: str = Form("", max_length=MAX_TEXT),
):
    """Read an uploaded CV and analyze it, optionally against a job.

    The job is either a collected listing (`job_id`) or pasted text (`job_text`);
    with neither, only the format checks and the role prediction run.
    """
    try:
        text, meta = extract_text(file.filename or "", file.file.read())
    except UnsupportedFile as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=422, detail="Dosya okunamadı; bozuk ya da şifreli olabilir.")
    return _full_analysis(text[:MAX_TEXT], meta, job_id, job_text)


class AnalyzeTextRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    page_count: int = 0
    table_count: int = 0
    job_id: str = ""
    job_text: str = Field("", max_length=MAX_TEXT)


@app.post("/analyze-text")
def analyze_text(req: AnalyzeTextRequest):
    """Re-score a CV that is already in the browser (new job, or after edits)."""
    meta = {"page_count": req.page_count, "table_count": req.table_count}
    return _full_analysis(req.text, meta, req.job_id, req.job_text)


class CvTextRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    job_title: str = Field("", max_length=300)


def _ndjson(events) -> StreamingResponse:
    """Model events as they happen, one JSON object per line."""
    try:
        first = next(events)     # surfaces "no model" as a proper HTTP error
    except improver.NoProvider as e:
        raise HTTPException(status_code=503, detail=str(e))

    def lines():
        yield json.dumps(first, ensure_ascii=False) + "\n"
        for event in events:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


class ImproveRequest(CvTextRequest):
    engine: Engine = "local"


@app.post("/improve-cv")
def improve_cv(req: ImproveRequest):
    """Stream correction proposals as NDJSON, one line per model call."""
    return _ndjson(improver.improve(to_blocks(req.text), req.text, req.job_title, req.engine))


class AdviseRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    engine: Engine = "local"


@app.post("/advise-cv")
def advise_cv(req: AdviseRequest):
    """Stream what a language model thinks of the CV: weak lines, strong lines, fitting roles."""
    return _ndjson(advisor.advise(to_blocks(req.text), req.text, req.engine))


@app.post("/recommend-jobs", response_model=list[MatchedJob])
def recommend_jobs(req: CvTextRequest):
    """Collected listings that fit the uploaded CV best."""
    cv = parse_cv(req.text)
    background = [cv.sections[s] for s in ("experience", "projects") if s in cv.sections]
    return match(MatchRequest(
        skills=cv.skills,
        top_n=8,
        summary=cv.sections.get("summary", "") or ("" if background else req.text[:1500]),
        experience=[b[:1500] for b in background],
    ))


class ExportItem(BaseModel):
    text: str
    bullet: bool = False


class ExportBlock(BaseModel):
    section: str
    heading: str = ""
    items: list[ExportItem]


class ExportRequest(BaseModel):
    blocks: list[ExportBlock] = Field(max_length=60)


@app.post("/export-docx")
def export_docx(req: ExportRequest):
    return Response(
        to_docx([b.model_dump() for b in req.blocks]),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="cv-duzeltilmis.docx"'},
    )


# Serve the built frontend (frontend/dist) if present, so the whole app runs
# from this single server. Mounted last so it doesn't shadow the API routes.
_FRONTEND_DIST = Path("frontend/dist")
if _FRONTEND_DIST.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
