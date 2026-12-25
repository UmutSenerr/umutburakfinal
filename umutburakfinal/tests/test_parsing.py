from pathlib import Path

import pytest

from src.parsing.cv_parser import parse_cv
from src.parsing.document import to_blocks

SAMPLES = Path(__file__).parent / "ornekler"
TR = (SAMPLES / "ornek_cv_tr.txt").read_text(encoding="utf-8")
EN = (SAMPLES / "ornek_cv_en.txt").read_text(encoding="utf-8")


def items(blocks, section):
    return [i for b in blocks if b.section == section for i in b.items]


@pytest.mark.parametrize("heading,section", [
    ("SKILLS", "skills"), ("Technical Skills", "skills"), ("EĞİTİM", "education"),
    ("İŞ DENEYİMİ", "experience"), ("Projeler:", "projects"),
])
def test_headings_match_in_any_case(heading, section):
    assert section in parse_cv(f"{'Ad Soyad ' * 8}\n{heading}\niçerik").sections


@pytest.mark.parametrize("text", [TR, EN])
def test_sample_sections_and_contact(text):
    cv = parse_cv(text)
    assert {"experience", "education", "skills"} <= set(cv.sections)
    assert cv.email and cv.phone and cv.name


def test_facts_are_not_editable_but_prose_is():
    blocks = to_blocks(TR)
    experience = items(blocks, "experience")
    assert [i.editable for i in experience] == [False, True, True, True, False, True]
    assert all(i.editable for i in items(blocks, "summary"))
    assert not any(i.editable for s in ("header", "education", "skills") for i in items(blocks, s))


def test_wrapped_bullet_is_joined():
    text = ("DENEYİM\n• müşteri verilerini temizleyip raporlama sistemine aktaran otomatik\n"
            "bir hat geliştirdim\n• ikinci madde")
    assert [i.text for i in items(to_blocks(text), "experience")] == [
        "müşteri verilerini temizleyip raporlama sistemine aktaran otomatik bir hat geliştirdim",
        "ikinci madde",
    ]


def test_no_text_is_lost_and_ids_are_unique():
    blocks = to_blocks(TR)
    joined = " ".join([b.heading for b in blocks] + [i.text for b in blocks for i in b.items])
    assert [w for w in TR.replace("•", "").split() if w not in joined] == []
    ids = [i.id for b in blocks for i in b.items]
    assert len(ids) == len(set(ids))
