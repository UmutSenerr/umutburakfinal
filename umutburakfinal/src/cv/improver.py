"""CV correction: rewrite prose items one by one, never add facts.

The language model proposes a rewrite for each editable item; `violation()`
then rejects any proposal that contains a number or a skill the CV doesn't
already have. The prompt asks for the same thing, but small local models don't
reliably obey prompts, so the rule is enforced in code.
"""
from __future__ import annotations

import json
import os
import re
from typing import Iterator

import requests

from ..matching.cv_evaluator import extract_skills
from ..parsing.cv_parser import _fold, find_skills
from ..parsing.document import Block, Item

OLLAMA_BASE = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct")
NUM_CTX = 4096            # one size for every call: Ollama reloads the model when it changes
BATCH_SIZE = 3            # small batches keep a 4B model accurate and the UI moving
CLOUD_BATCH_SIZE = 12     # free cloud plans limit the number of requests, not their size
MAX_GROWTH = 1.6          # a rewrite much longer than its source is padding or invention
MAX_NEW_WORDS = 0.3       # share of words that appear nowhere in the CV

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
            },
        }
    },
    "required": ["items"],
}

_SYSTEM = {
    "tr": (
        "Sen bir CV düzeltmenisin. Verilen numaralı satırların yalnız YAZIMINI ve ANLATIMINI düzelt.\n"
        "KURALLAR:\n"
        "- Anlam aynı kalsın. Yeni bilgi, amaç, sonuç, sayı ya da teknoloji EKLEME.\n"
        "- Bütün sayıları ve teknoloji adlarını koru; adları doğru yaz (python -> Python).\n"
        "- Edilgen anlatımı birinci tekil şahsa çevir (yapıldı -> yaptım).\n"
        "- Uzunluk yaklaşık aynı kalsın. Satır iyiyse aynen geri ver.\n"
        "ÖRNEK\n"
        "Girdi: 7. java ile stok takip programı yapıldı 4 şubede kullanıldı\n"
        'Çıktı: {"items":[{"id":7,"text":"Java ile 4 şubede kullanılan bir stok takip programı geliştirdim."}]}'
    ),
    "en": (
        "You are a CV proofreader. Fix only the GRAMMAR and WORDING of the numbered lines.\n"
        "RULES:\n"
        "- Keep the meaning. Do NOT add information, purposes, results, numbers or technologies.\n"
        "- Keep every number and technology name, spelled correctly.\n"
        "- Start job duties with a past-tense action verb, without 'I'.\n"
        "- Keep about the same length. Return a good line unchanged.\n"
        "EXAMPLE\n"
        "Input: 7. was responsible for make stock tracking app with java, used in 4 branches\n"
        'Output: {"items":[{"id":7,"text":"Built a stock tracking app with Java, used in 4 branches."}]}'
    ),
}

# Ordinary CV wording a rewrite may introduce without adding a fact (word stems).
_NEUTRAL = (
    "geliş tasar hazır oluş kullan sundu sunar rapor yönet uygul gerçe kurdu yazdı yaptı çalış sağla "
    "analiz düzen yürüt destek alanı konus üzeri aracı olara deney bilgi sahib mezun ayrıc birli farkl çeşit "
    "devel build built desig creat imple manag led lead maint wrote write perfo deliv work exper use "
    "respo contr suppo inclu acros and with for the to of in on by as from"
).split()

_TR_WORDS = {"ve", "ile", "bir", "için", "olarak", "yılında", "üzerinde", "kullanarak", "geliştirdim", "olan"}
_EN_WORDS = {"and", "the", "with", "for", "of", "in", "to", "using", "a", "on"}


class NoProvider(RuntimeError):
    """No language model is reachable."""


def detect_language(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    tr = sum(w in _TR_WORDS for w in words) + len(re.findall(r"[ğşıİ]", text)) / 4
    en = sum(w in _EN_WORDS for w in words)
    return "tr" if tr >= en else "en"


# --- truthfulness guard ---

def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text)}


def _skills(text: str) -> set[str]:
    return {s.lower() for s in find_skills(text)} | set(extract_skills(text))


def _new_word_share(after: str, cv_text: str) -> float:
    """Share of longer words whose stem is neither in the CV nor neutral wording."""
    known = {w[:5] for w in re.findall(r"\w+", _fold(cv_text))}
    words = [w for w in re.findall(r"\w+", _fold(after)) if len(w) > 3]
    new = [w for w in words if w[:5] not in known and not w.startswith(tuple(_NEUTRAL))]
    return len(new) / len(words) if words else 0.0


def violation(before: str, after: str, cv_text: str) -> str:
    """Why this rewrite can't be shown to the user; '' if it is fine."""
    if not after.strip():
        return "boş yanıt"
    if _numbers(after) - _numbers(before):
        return "satırda olmayan bir sayı ekledi"
    if _skills(after) - _skills(cv_text):
        return "CV'de olmayan bir beceri ekledi"
    if _numbers(before) - _numbers(after) or _skills(before) - _skills(after):
        return "satırdaki bir bilgiyi sildi"
    if len(after) > max(MAX_GROWTH * len(before), 80):
        return "satırı gereğinden fazla uzattı"
    if _new_word_share(after, cv_text) > MAX_NEW_WORDS:
        return "CV'de olmayan ifadeler ekledi"
    return ""


# --- providers ---

def _ollama_models() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def provider_status(engine: str = "local") -> dict:
    """The model behind the user's choice: "local" (Ollama) or "cloud" (OpenRouter)."""
    if engine != "cloud":
        return _local_status()
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        return {"provider": "none", "model": "", "local": False,
                "hint": "API anahtarı yok. .env dosyasına OPENROUTER_API_KEY yazıp siteyi yeniden aç."}
    from .llm_generator import OPENROUTER_MODELS
    return {"provider": "openrouter", "model": OPENROUTER_MODELS[0].split("/")[-1], "local": False}


def _local_status() -> dict:
    names = _ollama_models()
    if OLLAMA_MODEL in names:
        return {"provider": "ollama", "model": OLLAMA_MODEL, "local": True}
    return {"provider": "none", "model": "", "local": True,
            "hint": f"Ollama çalışmıyor ya da '{OLLAMA_MODEL}' kurulu değil."}


def _ask_ollama(system: str, user: str, schema: dict = SCHEMA, max_tokens: int = 600) -> str:
    r = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "format": schema,
            "keep_alive": "10m",
            "options": {"temperature": 0.1, "num_ctx": NUM_CTX, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=240,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def _ask(provider: str, system: str, user: str) -> str:
    if provider == "openrouter":
        from .llm_generator import _openrouter
        return _openrouter(system, user, 45)
    return _ask_ollama(system, user)


def _parse(reply: str) -> dict[int, dict]:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < 0:
        return {}
    try:
        data = json.loads(reply[start:end + 1])
        return {int(i["id"]): i for i in data.get("items", []) if "text" in i}
    except (ValueError, TypeError, KeyError, AttributeError):
        return {}


def _prompt(section: str, items: list[Item], job_title: str, lang: str) -> str:
    lines = "\n".join(f"{i.id}. {i.text}" for i in items)
    if lang == "tr":
        target = f"Hedef pozisyon (yalnız üslup için): {job_title}\n" if job_title else ""
        return f"{target}Bölüm: {section}\nSatırlar:\n{lines}"
    target = f"Target position (for tone only): {job_title}\n" if job_title else ""
    return f"{target}Section: {section}\nLines:\n{lines}"


def _batches(groups: list[tuple[Block, list[Item]]], size: int) -> list[tuple[Block, list[Item]]]:
    return [(block, items[k:k + size]) for block, items in groups for k in range(0, len(items), size)]


def improve(blocks: list[Block], cv_text: str, job_title: str = "", engine: str = "local") -> Iterator[dict]:
    """Yield events: start, one `batch` per model call, done. Raises NoProvider."""
    status = provider_status(engine)
    if status["provider"] == "none":
        raise NoProvider(status["hint"])

    provider = status["provider"]
    size = CLOUD_BATCH_SIZE if provider == "openrouter" else BATCH_SIZE
    batches = _batches([(b, [i for i in b.items if i.editable]) for b in blocks], size)
    lang = detect_language(cv_text)
    yield {"type": "start", "total": sum(len(b) for _, b in batches), "language": lang, **status}

    while batches:
        block, items = batches.pop(0)
        event = {"type": "batch", "section": block.section, "processed": len(items),
                 "changes": [], "rejected": [], "error": ""}
        try:
            answers = _parse(_ask(provider, _SYSTEM[lang],
                                  _prompt(block.heading or block.section, items, job_title, lang)))
            if not answers:
                event["error"] = "Model geçerli bir yanıt vermedi."
        except Exception as exc:
            if provider == "openrouter" and _local_status()["provider"] == "ollama":
                # Finish on this computer instead of failing (or waiting) line after line.
                provider = "ollama"
                batches = _batches([(block, items), *batches], BATCH_SIZE)
                yield {"type": "fallback", "reason": str(exc) or type(exc).__name__}
                continue
            answers = {}
            event["error"] = f"Model yanıt vermedi ({str(exc) if provider == 'openrouter' else type(exc).__name__})."
        for item in items:
            answer = answers.get(item.id)
            if not answer:
                continue
            after = re.sub(r"\s+", " ", str(answer["text"])).strip().lstrip("•-– ").strip()
            if after == item.text:
                continue
            why = violation(item.text, after, cv_text)
            if why:
                event["rejected"].append({"id": item.id, "why": why, "text": after})
            else:
                event["changes"].append({"id": item.id, "before": item.text, "after": after})
        yield event
    yield {"type": "done"}
