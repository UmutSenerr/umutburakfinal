"""CV reading: PDF/DOCX/TXT -> plain text -> structured fields.

The extractor is rule-based on purpose: it is deterministic, needs no model
download, and every field it returns is something literally present in the
file (nothing is inferred or invented). Format observations (tables, page
count, missing text layer) are collected here too so the analyzer can turn
them into ATS warnings.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field, asdict

from ..matching.skills_vocab import SKILLS_VOCAB

MAX_BYTES = 5 * 1024 * 1024  # reject anything above 5 MB

# Heading keywords per section (normalized: lowercase, Turkish-folded).
SECTION_HEADINGS: dict[str, list[str]] = {
    "summary": ["özet", "hakkımda", "profil", "summary", "profile", "about me", "objective", "career objective",
                "professional summary", "career summary", "kariyer özeti", "kariyer hedefi", "ön yazı", "kişisel özet"],
    "experience": ["deneyim", "iş deneyimi", "iş tecrübesi", "tecrübe", "experience", "work experience",
                   "professional experience", "employment", "employment history", "iş deneyimleri", "deneyimler", "staj", "stajlar",
                   "staj deneyimi", "internships"],
    "education": ["eğitim", "eğitim bilgileri", "education", "academic background"],
    "skills": ["beceriler", "yetenekler", "yetkinlikler", "teknik beceriler", "skills", "technical skills",
               "core competencies", "technologies"],
    "projects": ["projeler", "projects", "personal projects"],
    "certifications": ["sertifikalar", "kurslar", "certifications", "certificates", "courses"],
    "languages": ["diller", "yabancı dil", "yabancı diller", "languages"],
    # Recognised only so their lines don't leak into the previous section.
    "other": ["referanslar", "hobiler", "ilgi alanları", "gönüllülük", "ödüller", "yayınlar", "iletişim",
              "references", "interests", "hobbies", "volunteering", "awards", "publications", "contact"],
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_RE = re.compile(r"(?<!\d)(\+?\d[\d\s().-]{8,}\d)(?!\d)")
_URL_RE = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)/[\w\-./%]+", re.I)
_DATE_RE = re.compile(
    r"\b(?:0?[1-9]|1[0-2])[/.](?:19|20)\d{2}\b"
    r"|\b(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|present|günümüz|devam|halen)\b"
    r"|\b(?:ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık"
    r"|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-zçğıöşü]*\.?\s+(?:19|20)\d{2}\b",
    re.I,
)
_BULLET_RE = re.compile(r"^\s*[•\-–*▪●◦·]\s+")


@dataclass
class ParsedCV:
    text: str
    name: str = ""
    email: str = ""
    phone: str = ""
    links: list[str] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)
    skills: list[str] = field(default_factory=list)
    word_count: int = 0
    page_count: int = 0          # 0 = unknown (DOCX / TXT)
    table_count: int = 0
    bullet_count: int = 0
    date_count: int = 0
    notes: list[str] = field(default_factory=list)   # extraction problems

    def to_dict(self) -> dict:
        return asdict(self)


class UnsupportedFile(ValueError):
    pass


def _fold(text: str) -> str:
    """Lowercase with Turkish dotted/dotless I handled (str.lower mangles 'İ')."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _heading_key(text: str) -> str:
    """Case- and dotless-i-insensitive key: 'SKILLS', 'Skills' and 'EĞİTİM' all match."""
    return _fold(text).replace("ı", "i")


_HEADING_LOOKUP = {_heading_key(w): section for section, words in SECTION_HEADINGS.items() for w in words}


def extract_text(filename: str, data: bytes) -> tuple[str, dict]:
    """Return (text, meta) where meta has page_count / table_count."""
    if len(data) > MAX_BYTES:
        raise UnsupportedFile("Dosya 5 MB sınırını aşıyor.")
    name = filename.lower()
    if name.endswith(".pdf"):
        return _read_pdf(data)
    if name.endswith(".docx"):
        return _read_docx(data)
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="replace"), {"page_count": 0, "table_count": 0}
    raise UnsupportedFile("Desteklenen biçimler: PDF, DOCX, TXT.")


def _read_pdf(data: bytes) -> tuple[str, dict]:
    import pdfplumber
    pages, tables = [], 0
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
            tables += len(page.find_tables())
        count = len(pdf.pages)
    return "\n".join(pages), {"page_count": count, "table_count": tables}


def _is_list_item(paragraph) -> bool:
    """Word stores bullets as formatting, so they are absent from paragraph.text."""
    properties = paragraph._p.pPr
    has_numbering = properties is not None and properties.numPr is not None
    return has_numbering or (paragraph.style.name or "").startswith("List")


def _read_docx(data: bytes) -> tuple[str, dict]:
    import docx
    document = docx.Document(io.BytesIO(data))
    lines = [f"• {p.text}" if p.text.strip() and _is_list_item(p) else p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines), {"page_count": 0, "table_count": len(document.tables)}


def _heading_of(line: str) -> str | None:
    stripped = line.strip().strip(":•-–*#").strip()
    if not stripped or len(stripped) > 40:
        return None
    return _HEADING_LOOKUP.get(_heading_key(stripped))


def split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        heading = _heading_of(line)
        if heading:
            current = heading
            sections.setdefault(current, [])
        elif current:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def _skill_pattern(form: str) -> re.Pattern:
    # Boundaries that treat letters/digits/+/# as part of a token, so "java"
    # does not fire inside "javascript" and "c" not inside "c++".
    return re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(form.strip()) + r"(?![A-Za-z0-9+#])", re.I)


_SKILL_PATTERNS = [
    (canonical, [_skill_pattern(f) for f in forms])
    for canonical, forms in SKILLS_VOCAB.items()
]


def find_skills(text: str) -> list[str]:
    """Canonical skills whose surface forms appear in the text (word-bounded)."""
    return [c for c, patterns in _SKILL_PATTERNS if any(p.search(text) for p in patterns)]


def _guess_name(text: str) -> str:
    for line in text.splitlines()[:6]:
        line = line.strip()
        if not line or "@" in line or any(ch.isdigit() for ch in line):
            continue
        if 2 <= len(line.split()) <= 4 and _heading_of(line) is None:
            return line
    return ""


def parse_cv(text: str, meta: dict | None = None) -> ParsedCV:
    meta = meta or {}
    text = text.replace("\r\n", "\n").replace("\x00", "")
    cv = ParsedCV(text=text)
    cv.page_count = meta.get("page_count", 0)
    cv.table_count = meta.get("table_count", 0)
    cv.word_count = len(text.split())

    if len(text.strip()) < 50:
        cv.notes.append("Metin çıkarılamadı; dosya taranmış bir görüntü olabilir.")
        return cv

    email = _EMAIL_RE.search(text)
    phone = _PHONE_RE.search(text)
    cv.email = email.group(0) if email else ""
    cv.phone = phone.group(1).strip() if phone else ""
    cv.links = sorted({m.group(0) for m in _URL_RE.finditer(text)})
    cv.name = _guess_name(text)
    cv.sections = split_sections(text)
    cv.skills = find_skills(text)
    cv.bullet_count = sum(1 for line in text.splitlines() if _BULLET_RE.match(line))
    cv.date_count = len(_DATE_RE.findall(text))
    return cv
