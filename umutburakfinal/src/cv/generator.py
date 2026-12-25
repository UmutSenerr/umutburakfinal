"""Baseline CV generation, tailored to a single job listing.

Ethical constraint (see README): only the user's own declared skills and
experience bullets are used. The job only influences *ordering and emphasis*
(which skills/bullets surface first), never invention of new content.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..schema import JobListing
from ..matching.matcher import extract_job_skills, normalize_user_skills


@dataclass
class CandidateProfile:
    full_name: str
    email: str = ""
    summary: str = ""
    education: str = ""
    skills: list[str] = field(default_factory=list)
    experience: list[str] = field(default_factory=list)  # free-text bullet points


def generate_cv(profile: CandidateProfile, job: JobListing) -> str:
    job_skills = {s.lower() for s in extract_job_skills(job)}
    normalized_skills = normalize_user_skills(profile.skills)

    ordered_skills = sorted(
        normalized_skills,
        key=lambda s: s.lower() not in job_skills,  # matched skills first
    )
    ordered_experience = sorted(
        profile.experience,
        key=lambda bullet: not any(js in bullet.lower() for js in job_skills),
    )

    lines = [f"# {profile.full_name}"]
    if profile.email:
        lines.append(profile.email)
    lines.append("")
    lines.append(f"## Başvurulan pozisyon: {job.title} — {job.company_name}")
    lines.append("")

    if profile.summary:
        lines.append("## Özet")
        lines.append(profile.summary)
        lines.append("")

    if profile.education:
        lines.append("## Eğitim")
        lines.append(profile.education)
        lines.append("")

    if ordered_skills:
        lines.append("## Beceriler")
        lines.append(", ".join(ordered_skills))
        lines.append("")

    if ordered_experience:
        lines.append("## Deneyim")
        for bullet in ordered_experience:
            lines.append(f"- {bullet}")
        lines.append("")

    return "\n".join(lines)
