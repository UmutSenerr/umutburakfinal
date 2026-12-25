"""CV analysis: ATS-style format checks + skill coverage against a job.

Scoring is a transparent heuristic, not a model output: every point comes from
a named check, and the report returns the checks themselves so the UI can show
*why* a score is what it is. Following the product principle, the
analyzer never suggests claiming a skill the candidate lacks; missing skills
are reported as gaps, with advice to add them only if they are genuinely held.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from .cv_parser import ParsedCV, find_skills

SKILL_WEIGHT = 0.7   # share of the overall score when a job is given
ATS_WEIGHT = 0.3


@dataclass
class Check:
    id: str
    label: str
    passed: bool
    weight: int
    tip: str = ""        # shown only when the check fails


def ats_checks(cv: ParsedCV) -> list[Check]:
    pages = cv.page_count
    checks = [
        Check("email", "E-posta adresi bulundu", bool(cv.email), 10,
              "İletişim için bir e-posta adresi ekle; ATS sistemleri bunu arar."),
        Check("phone", "Telefon numarası bulundu", bool(cv.phone), 5,
              "Telefon numaranı ekle."),
        Check("links", "LinkedIn / GitHub bağlantısı var", bool(cv.links), 5,
              "Varsa LinkedIn ve GitHub profil bağlantılarını ekle."),
        Check("experience", "Deneyim bölümü tanındı",
              "experience" in cv.sections or "projects" in cv.sections, 15,
              "'Deneyim' ya da 'Projeler' başlığı kullan; standart başlıklar ATS tarafından tanınır."),
        Check("education", "Eğitim bölümü tanındı", "education" in cv.sections, 10,
              "'Eğitim' başlığıyla bir bölüm ekle."),
        Check("skills_section", "Beceriler bölümü tanındı", "skills" in cv.sections, 10,
              "Teknik becerilerini 'Beceriler' başlığı altında listele."),
        Check("dates", "Tarih aralıkları okunabiliyor", cv.date_count >= 2, 10,
              "Deneyim ve eğitimde tarihleri 'Ocak 2022 – Haziran 2023' ya da '2022 – 2023' biçiminde yaz."),
        Check("bullets", "Madde işaretleriyle yazılmış", cv.bullet_count >= 3, 5,
              "Deneyimlerini kısa madde işaretleri halinde yaz."),
        Check("length", "Uzunluk uygun (150–900 kelime)", 150 <= cv.word_count <= 900, 10,
              "CV'n çok kısa ya da çok uzun; genelde 1–2 sayfa (yaklaşık 300–700 kelime) idealdir."),
        Check("tables", "Tablo kullanılmamış", cv.table_count == 0, 10,
              "Tablolar birçok ATS'de yanlış okunur; düz metin ve başlıklarla yaz."),
    ]
    if pages:
        checks.append(Check("pages", "En fazla 2 sayfa", pages <= 2, 5,
                            "CV'n 2 sayfayı geçiyor; en önemli bilgileri öne al."))
    return checks


def _ats_score(checks: list[Check]) -> int:
    total = sum(c.weight for c in checks)
    earned = sum(c.weight for c in checks if c.passed)
    return round(100 * earned / total) if total else 0


def analyze(cv: ParsedCV, job_text: str = "", job_title: str = "") -> dict:
    """Build the report. `job_text` empty -> format-only analysis."""
    checks = ats_checks(cv)
    ats = _ats_score(checks)

    report: dict = {
        "ats_score": ats,
        "checks": [asdict(c) for c in checks],
        "job_title": job_title,
        "skill_score": None,
        "overall_score": ats,
        "matched_skills": [],
        "missing_skills": [],
        "extra_skills": list(cv.skills),
        "suggestions": [],
    }

    if not job_text.strip():
        report["suggestions"] = [c.tip for c in checks if not c.passed]
        return report

    job_skills = find_skills(f"{job_title}\n{job_text}")
    cv_skills = {s.lower() for s in cv.skills}
    matched = [s for s in job_skills if s.lower() in cv_skills]
    missing = [s for s in job_skills if s.lower() not in cv_skills]
    report["matched_skills"] = matched
    report["missing_skills"] = missing
    report["extra_skills"] = [s for s in cv.skills if s.lower() not in {j.lower() for j in job_skills}]

    suggestions = []
    if job_skills:
        skill_score = round(100 * len(matched) / len(job_skills))
        report["skill_score"] = skill_score
        report["overall_score"] = round(SKILL_WEIGHT * skill_score + ATS_WEIGHT * ats)
        if missing:
            suggestions.append(
                "İlanda geçen ama CV'nde görünmeyen beceriler: "
                + ", ".join(missing)
                + ". Bunlardan gerçekten sahip olduklarını deneyim ya da beceri bölümüne ekle; "
                  "sahip olmadığın bir beceriyi yazma."
            )
    else:
        suggestions.append(
            "İlan metninde tanınan bir teknik beceri bulunamadı; beceri skoru hesaplanmadı."
        )
    suggestions += [c.tip for c in checks if not c.passed]
    report["suggestions"] = suggestions
    return report
