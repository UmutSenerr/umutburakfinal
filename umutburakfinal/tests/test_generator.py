import pytest

from src.cv import llm_generator
from src.cv.generator import CandidateProfile
from src.matching.matcher import extract_job_skills
from src.schema import JobListing

JOB = JobListing(source="t", source_id="1", url="", title="Data Analyst", company_name="X", description_text="Python SQL")
PROFILE = CandidateProfile("Deniz Örnek", skills=["Python"], experience=["3 rapor hazırladım"])


def generate(monkeypatch, reply):
    monkeypatch.setattr(llm_generator, "_ollama", lambda *a: reply)
    return llm_generator.generate_cv_llm(PROFILE, JOB)


def test_plain_headings_become_markdown(monkeypatch):
    text, mode = generate(monkeypatch, "Deniz Örnek\n\nBeceriler\nPython\n\n**Deneyim**\n- 3 rapor hazırladım")
    assert mode == "ollama"
    assert "# Deniz Örnek" in text and "## Beceriler" in text and "## Deneyim" in text


def test_invented_skill_falls_back_to_the_plain_generator(monkeypatch):
    text, mode = generate(monkeypatch, "Deniz Örnek\n\nBeceriler\nPython, Docker")
    assert mode == "baseline" and "Docker" not in text


def test_prompt_has_the_ad_and_only_skills_the_candidate_has():
    job = JobListing(source="t", source_id="2", url="", title="Data Engineer", company_name="X",
                     description_text="We need Python, Airflow and Kubernetes.\nYou build data pipelines.")
    profile = CandidateProfile("Deniz Örnek", skills=["Excel", "python", "Airflow"], experience=["docker ile servis kurdum"])
    assert llm_generator.relevant_skills(profile, job) == ["Python", "Airflow"]
    prompt = llm_generator._prompt(profile, job)
    assert "You build data pipelines." in prompt
    emphasize = next(line for line in prompt.splitlines() if line.startswith("EMPHASIZE"))
    assert "Python, Airflow" in emphasize and "Kubernetes" not in emphasize


def test_candidate_language_and_relevant_order_do_not_depend_on_the_model():
    job = JobListing(source="t", source_id="5", url="", title="Entwickler", company_name="X",
                     description_text="Wir suchen Erfahrung mit SQL und Agile in der Entwicklung.")
    profile = CandidateProfile("Alex Sample", skills=["Git", "SQL"],
                               experience=["moved the app to docker", "wrote reports with sql"])
    prompt = llm_generator._prompt(profile, job)
    assert "polished CV in English" in prompt
    assert "Skills: SQL, Git" in prompt
    assert prompt.index("wrote reports") < prompt.index("moved the app")


def test_rejected_cv_is_retried_without_the_ad(monkeypatch):
    prompts = []

    def model(_system, user, _timeout):
        prompts.append(user)
        return "Deniz Örnek\n\nBeceriler\nPython" + (", SQL" if "Job ad:" in user else "")

    monkeypatch.setattr(llm_generator, "_ollama", model)
    text, mode = llm_generator.generate_cv_llm(PROFILE, JOB)
    assert mode == "ollama" and "SQL" not in text and len(prompts) == 2


@pytest.mark.parametrize("remark", [
    "*Note: All content is derived from the candidate.*",
    "---\n**Not:** Hiçbir bilgi eklenmedi.\nTüm bilgiler adaydan alındı.",
])
def test_closing_remark_is_removed(monkeypatch, remark):
    text, mode = generate(monkeypatch, f"Deniz Örnek\n\nDeneyim\n- 3 rapor hazırladım\n\n{remark}")
    assert mode == "ollama" and text.endswith("- 3 rapor hazırladım")


def test_long_ad_is_cut_to_fit_the_model():
    job = JobListing(source="t", source_id="3", url="", title="T", company_name="X", description_text="kelime " * 3000)
    assert len(llm_generator._job_excerpt(job)) <= llm_generator.MAX_JOB_CHARS + 4


def test_skill_copied_from_the_ad_is_rejected(monkeypatch):
    # JOB asks for SQL; the candidate never mentioned it.
    text, mode = generate(monkeypatch, "Deniz Örnek\n\nBeceriler\nPython, SQL")
    assert mode == "baseline" and "SQL" not in text


@pytest.mark.parametrize("ad, expected", [
    ("Topics for the rest of our clients. Go here to apply. Trust us.", []),
    ("Go-Live support", []),
    ("Services in Go, TypeScript and RESTful APIs, microservices", ["Go", "Microservices", "REST", "TypeScript"]),
])
def test_job_skills_are_whole_words(ad, expected):
    job = JobListing(source="t", source_id="4", url="", title="", company_name="X", description_text=ad)
    assert sorted(extract_job_skills(job)) == expected
