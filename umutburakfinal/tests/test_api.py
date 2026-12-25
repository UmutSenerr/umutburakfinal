"""Runs against the real trained models (no language model needed)."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.cv import improver

SAMPLES = Path(__file__).parent / "ornekler"
TR = (SAMPLES / "ornek_cv_tr.txt").read_text(encoding="utf-8")
EN = (SAMPLES / "ornek_cv_en.txt").read_text(encoding="utf-8")
DATA_JOB = ("Veri Bilimcisi arıyoruz. Python, SQL, makine öğrenmesi, PyTorch, scikit-learn, pandas, "
            "Docker, AWS ve Power BI deneyimi olan takım arkadaşı.")
HR_JOB = "İnsan kaynakları uzmanı arıyoruz. Bordro, işe alım, performans yönetimi ve Excel deneyimi şart."

client = TestClient(main.app)


def analyze(text, job_text="", name="cv.txt"):
    data = text if isinstance(text, bytes) else text.encode("utf-8")
    return client.post("/analyze-cv", files={"file": (name, data)}, data={"job_text": job_text})


def test_matching_job_scores_higher_than_unrelated_job():
    good = analyze(TR, DATA_JOB).json()["match"]
    bad = analyze(TR, HR_JOB).json()["match"]
    assert good["score"] > bad["score"] + 15
    assert "aws" in good["missing_skills"] and "python" in good["matched_skills"]


def test_score_is_the_documented_weighted_sum():
    m = analyze(TR, DATA_JOB).json()["match"]
    p = m["parts"]
    assert m["score"] == pytest.approx(0.5 * p["learned"] + 0.3 * p["semantic"] + 0.2 * p["skills"], abs=0.2)


def test_role_prediction_on_english_cv():
    roles = analyze(EN).json()["roles"]
    assert roles["top"][0]["role"] == "Java Developer" and roles["confident"]


def test_without_job_there_is_no_match_score():
    body = analyze(TR).json()
    assert body["match"] is None and body["ats"]["score"] > 0


def test_pdf_and_docx_roundtrip():
    from reportlab.pdfgen import canvas
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer)
    for n, line in enumerate(EN.splitlines()):
        page.drawString(40, 800 - 16 * n, line.replace("•", "-"))
    page.save()
    pdf = analyze(buffer.getvalue(), name="cv.pdf").json()
    assert pdf["parsed"]["email"] == "alex.sample@example.com" and pdf["parsed"]["page_count"] == 1

    exported = client.post("/export-docx", json={"blocks": analyze(TR).json()["blocks"]})
    again = analyze(exported.content, name="cv.docx").json()
    assert again["parsed"]["name"] == "Deniz Örnek"
    assert again["parsed"]["bullet_count"] == 5          # Word bullets survive
    assert again["blocks"] == analyze(TR).json()["blocks"]
    assert {"experience", "skills", "education"} <= set(again["parsed"]["sections"])


@pytest.mark.parametrize("name,data,code", [
    ("cv.exe", b"x", 400), ("cv.pdf", b"not a pdf", 422), ("cv.txt", b"x" * (6 * 1024 * 1024), 400),
])
def test_bad_files_get_a_clear_error(name, data, code):
    response = analyze(data, name=name)
    assert response.status_code == code and response.json()["detail"]


def test_unreadable_cv_is_not_scored():
    body = analyze("kısa", DATA_JOB).json()
    assert body["parsed"]["notes"] and body["match"] is None


def test_improve_without_a_model_says_so(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(improver, "_ollama_models", lambda: [])
    assert client.post("/improve-cv", json={"text": TR}).status_code == 503


@pytest.mark.skipif(not main.PROCESSED_PATH.exists(), reason="ilan verisi yok")
def test_recommendation_can_be_compared():
    jobs = client.post("/recommend-jobs", json={"text": EN}).json()
    assert 0 < len(jobs) <= 8
    body = client.post("/analyze-text", json={"text": EN, "job_id": jobs[0]["job_id"]}).json()
    assert body["job_title"] == jobs[0]["title"] and body["match"]["score"] >= 0
