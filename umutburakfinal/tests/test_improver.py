import json

import pytest

from src.cv import improver
from src.parsing.document import to_blocks

CV = "DENEYİM\n• python ile 3 tane rapor yazıldı ve ekibe sunuldu\nBECERİLER\nPython, SQL"
BEFORE = "python ile 3 tane rapor yazıldı ve ekibe sunuldu"


@pytest.mark.parametrize("after,ok", [
    ("Python ile 3 rapor hazırlayıp ekibe sundum.", True),
    ("Python ile 3 rapor hazırlayıp verimliliği %40 artırdım.", False),    # invented number
    ("Python ve Docker ile 3 rapor hazırladım.", False),                   # invented skill
    ("Üç rapor hazırlayıp ekibe sundum.", False),                          # dropped facts
    ("Python ile 3 rapor hazırladım. " + "Ekip çalışmasına katkı verdim. " * 6, False),
    ("Python ile 3 rapor sunarak stratejik karar süreçlerine katkı verdim.", False),   # invented purpose
    ("", False),
])
def test_guard(after, ok):
    assert (improver.violation(BEFORE, after, CV) == "") is ok


def run(monkeypatch, reply):
    monkeypatch.setattr(improver, "provider_status",
                        lambda engine: {"provider": "ollama", "model": "test", "local": True})
    monkeypatch.setattr(improver, "_ask_ollama", lambda system, user: reply)
    return list(improver.improve(to_blocks(CV), CV))


def test_valid_proposal_is_streamed(monkeypatch):
    item = next(i for b in to_blocks(CV) for i in b.items if i.editable)
    good = {"id": item.id, "text": "Python ile 3 rapor hazırlayıp ekibe sundum."}
    events = run(monkeypatch, json.dumps({"items": [good]}))
    assert [e["type"] for e in events] == ["start", "batch", "done"]
    assert events[1]["changes"][0]["before"] == BEFORE


def test_invented_fact_never_reaches_the_client(monkeypatch):
    item = next(i for b in to_blocks(CV) for i in b.items if i.editable)
    bad = {"id": item.id, "text": "Python ile 3 raporu 50 kişiye sundum."}
    batch = run(monkeypatch, json.dumps({"items": [bad]}))[1]
    assert batch["changes"] == [] and len(batch["rejected"]) == 1


def test_garbage_reply_is_reported(monkeypatch):
    assert run(monkeypatch, "üzgünüm")[1]["error"]


def test_language_detection():
    assert improver.detect_language(CV) == "tr"
    assert improver.detect_language("built APIs with Java and led the team") == "en"
