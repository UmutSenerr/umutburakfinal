"""The OpenRouter path, against a fake server: no key and no network needed."""
import json

import pytest
import requests

from src.cv import improver, llm_generator
from src.parsing.document import to_blocks

CV = "DENEYİM\n" + "\n".join(f"• python ile {n} tane rapor yazıldı ve sunuldu" for n in range(2, 7))


class Reply:
    def __init__(self, status, content=""):
        self.status_code, self.content_text, self.text = status, content, content

    def json(self):
        return {"choices": [{"message": {"content": self.content_text}}]}


@pytest.fixture
def cloud(monkeypatch):
    calls = []
    replies = []

    def post(url, headers, json, timeout):
        assert url == llm_generator.OPENROUTER_URL and headers["Authorization"] == "Bearer test-anahtari"
        calls.append(json)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-anahtari")
    monkeypatch.setattr(llm_generator.requests, "post", post)
    monkeypatch.setattr(llm_generator.time, "sleep", lambda _: None)
    monkeypatch.setattr(llm_generator, "OPENROUTER_MODELS", ["a/bir", "b/iki"])   # not from .env
    monkeypatch.setattr(improver, "_ollama_models", lambda: [improver.OLLAMA_MODEL])
    return calls, replies


def corrected(user):
    ids = [int(line.split(".")[0]) for line in user.splitlines() if line[:1].isdigit()]
    items = [i for b in to_blocks(CV) for i in b.items if i.id in ids]
    return json.dumps({"items": [{"id": i.id, "text": i.text.replace("python", "Python")} for i in items]})


def test_cloud_corrects_all_lines_in_one_request(cloud):
    calls, replies = cloud
    ids = "\n".join(f"{i.id}. x" for b in to_blocks(CV) for i in b.items if i.editable)
    replies.append(Reply(200, corrected(ids)))
    events = list(improver.improve(to_blocks(CV), CV, engine="cloud"))
    assert events[0]["local"] is False and len(calls) == 1
    assert len(events[1]["changes"]) == 5


@pytest.mark.parametrize("reply, reason", [
    (Reply(401), "geçersiz"), (Reply(402), "bakiyesi"), (Reply(429), "sınırı"),
    (Reply(429, "temporarily rate-limited upstream"), "yoğun"),
    (Reply(404), "HTTP 404"), (requests.ConnectionError(), "bağlantı"), (requests.Timeout(), "zaman aşımı"),
])
def test_cloud_failure_finishes_on_this_computer(cloud, monkeypatch, reply, reason):
    calls, replies = cloud
    replies += [reply] * 10
    monkeypatch.setattr(improver, "_ask_ollama", lambda system, user: corrected(user))
    events = list(improver.improve(to_blocks(CV), CV, engine="cloud"))
    assert [e["type"] for e in events] == ["start", "fallback", "batch", "batch", "done"]
    assert reason in events[1]["reason"]
    assert sum(len(e.get("changes", [])) for e in events) == 5
    assert sum(e.get("processed", 0) for e in events) == events[0]["total"]
    if reply.__class__ is Reply and reply.status_code == 401:
        assert len(calls) == 1      # a bad key is not retried with every model


def test_missing_model_moves_on_to_the_next_one(cloud):
    calls, replies = cloud
    replies += [Reply(404), Reply(200, "tamam")]
    assert llm_generator._openrouter("s", "u", 5) == "tamam"
    assert calls[0]["model"] != calls[1]["model"]


def test_local_choice_never_contacts_the_cloud(cloud, monkeypatch):
    calls, _ = cloud
    monkeypatch.setattr(improver, "_ask_ollama", lambda system, user: corrected(user))
    monkeypatch.setattr(llm_generator, "_ollama", lambda *a: "Deniz")
    events = list(improver.improve(to_blocks(CV), CV))
    profile = llm_generator.CandidateProfile("Deniz")
    job = llm_generator.JobListing(source="t", source_id="1", url="", title="T", company_name="X", description_text="")
    assert events[0]["local"] is True
    assert llm_generator.generate_cv_llm(profile, job)[1] == "ollama"
    assert calls == []


def test_cloud_choice_writes_the_cv_in_the_cloud(cloud):
    calls, replies = cloud
    replies.append(Reply(200, "Deniz"))
    job = llm_generator.JobListing(source="t", source_id="1", url="", title="T", company_name="X", description_text="")
    assert llm_generator.generate_cv_llm(llm_generator.CandidateProfile("Deniz"), job, engine="cloud")[1] == "openrouter"
    assert len(calls) == 1


def test_cloud_choice_without_a_key_explains_itself():
    status = improver.provider_status("cloud")
    assert status["provider"] == "none" and "anahtar" in status["hint"]
