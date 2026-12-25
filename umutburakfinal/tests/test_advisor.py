import json

import pytest

from src.cv import advisor, improver
from src.parsing.document import to_blocks

CV = ("Deniz Örnek\ndeniz@example.com | 0555 000 00 00\nDENEYİM\n• python ile 3 tane rapor yazıldı ve ekibe sunuldu\n"
      "• veri temizleme işleri yapıldı tamamlandı\nBECERİLER\nPython, SQL")
REPORT, CLEANING = [i.id for b in to_blocks(CV) for i in b.items if i.editable]
PARTS = {p.key: p for p in advisor.PARTS}


def check(key, *rows):
    _, seen, _ = advisor._prompt(advisor._review_blocks(to_blocks(CV)))
    return advisor._check(PARTS[key], list(rows), seen, set(), CV)[0]


def weak(**change):
    return {"copy": "veri temizleme işleri yapıldı", "line": CLEANING, "problem": "Amacı belli değil.",
            "question": "Veriyi kim kullandı?", **change}


def test_advice_shows_the_line_from_the_cv():
    assert check("improvements", weak())[0]["line"] == "veri temizleme işleri yapıldı tamamlandı"


@pytest.mark.parametrize("change", [
    {"line": 999}, {"line": "7"}, {"line": REPORT},             # no such line; comment is about another line
    {"copy": "bambaşka bir satır metni"}, {"copy": ""},
    {"problem": "Hatayı %40 azaltmışsın."}, {"problem": "Docker kullanımın belirsiz."},
    {"question": ""}, {"question": None},
])
def test_ungrounded_advice_is_dropped(change):
    assert check("improvements", weak(**change)) == []


def test_common_spelling_slip_is_fixed():
    assert check("improvements", weak(problem="Amacını yazmamışsın, işi belirtmişsın."))[0]["problem"].endswith("belirtmişsin.")


def test_invented_skill_in_a_role_is_dropped():
    assert check("roles", {"name": "DevOps", "why": "Kubernetes kullanmışsın."}) == []


def run(monkeypatch, reply):
    prompts = []

    def ask(system, user, schema, max_tokens):
        prompts.append(user)
        return reply(user) if callable(reply) else reply

    monkeypatch.setattr(improver, "_ollama_models", lambda: [improver.OLLAMA_MODEL])
    monkeypatch.setattr(improver, "_ask_ollama", ask)
    return list(advisor.advise(to_blocks(CV), CV)), prompts


def test_contact_details_are_not_sent_and_a_line_is_used_once(monkeypatch):
    row = {**weak(), "why": "Net.", "name": "Veri Analisti"}
    events, prompts = run(monkeypatch, json.dumps({"items": [row]}))
    assert [e["type"] for e in events] == ["start", "part", "part", "part", "done"]
    assert [len(e["items"]) for e in events[1:4]] == [1, 0, 1]
    assert not any("deniz" in p.lower() or "0555" in p for p in prompts)


def test_garbage_reply_is_reported(monkeypatch):
    events, _ = run(monkeypatch, "üzgünüm")
    assert all(e["error"] for e in events if e["type"] == "part")


def test_cloud_failure_continues_on_this_computer(monkeypatch):
    from src.cv import llm_generator

    def fail(*_):
        raise llm_generator.CloudError("bakiye yetersiz")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-anahtari")
    monkeypatch.setattr(llm_generator, "_openrouter", fail)
    monkeypatch.setattr(improver, "_ollama_models", lambda: [improver.OLLAMA_MODEL])
    monkeypatch.setattr(improver, "_ask_ollama", lambda *a: json.dumps({"items": []}))
    events = list(advisor.advise(to_blocks(CV), CV, "cloud"))
    assert [e["type"] for e in events] == ["start", "fallback", "part", "part", "part", "done"]
