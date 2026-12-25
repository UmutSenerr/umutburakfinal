"""AI review of a CV; no job ad needed.

The model points at numbered CV lines and comments on them. The UI shows the
line from the CV itself, never the model's copy, and `_grounded()` drops any
comment that mentions a number or a skill the CV doesn't have.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterator

from ..parsing.cv_parser import _EMAIL_RE, _URL_RE, _fold
from ..parsing.document import Block, Item
from . import improver
from .improver import NoProvider, _numbers, _skills

MAX_CV_CHARS = 6000      # fits the local model's context together with the answer
MAX_TOKENS = 500


@dataclass(frozen=True)
class Part:
    key: str
    fields: tuple[str, ...]
    limit: int
    task: str


# One short call per part: a small local model is slow and loses focus on long answers,
# and the user sees each part as soon as it is ready. The most useful part comes first.
PARTS = (
    Part("improvements", ("copy", "line", "problem", "question"), 3,
         "CV'deki en zayıf 2-3 satırı seç. Zayıf satır: ne yapıldığı, kimin için yapıldığı ya da sonucu belli olmayan satır.\n"
         "copy: seçtiğin satırın ilk 5 kelimesi, aynen. line: o satırın numarası. "
         "problem: satırda hangi bilgi eksik. question: adayın satırı güçlendirmek için cevaplaması gereken tek soru; "
         "cevabı satırda zaten yazıyorsa sorma.\n"
         "Örnek satır: '99. depo programı yapıldı'\n"
         'Örnek öğe: {"copy":"depo programı yapıldı","line":99,"problem":"Programın ne işe yaradığı ve senin payın belli değil.",'
         '"question":"Programı kimler, hangi iş için kullandı?"}'),
    Part("strengths", ("copy", "line", "why"), 2,
         "CV'deki en güçlü 2 satırı seç. Güçlü satır: ne yapıldığını, hangi araçla yapıldığını ve sonucunu somut anlatan satır.\n"
         "copy: seçtiğin satırın ilk 5 kelimesi, aynen. line: o satırın numarası. "
         "why: satırdaki hangi somut bilgi onu güçlü yapıyor.\n"
         "Örnek satır: '98. java ile stok programı yazdım, 4 şube kullanıyor'\n"
         'Örnek öğe: {"copy":"java ile stok programı yazdım","line":98,"why":"Kullandığın dili ve programı 4 şubenin kullandığını yazmışsın."}'),
    Part("roles", ("name", "why"), 2,
         "Bu CV'ye en çok uyan 2 pozisyonu yaz.\n"
         "name: pozisyonun yaygın adı. why: CV'deki hangi deneyim ya da beceri bu işe uyuyor.\n"
         'Örnek öğe: {"name":"Java Geliştirici","why":"Java ile stok programı yazmışsın."}'),
)


def _schema(part: Part, free: list[Item]) -> dict:
    """`free`: the lines the model may still pick; the schema makes any other choice impossible."""
    fields = {f: {"type": "integer" if f == "line" else "string"} for f in part.fields}
    if "line" in fields:
        fields["copy"]["enum"] = [" ".join(i.text.split()[:5]) for i in free]
        fields["line"]["enum"] = [i.id for i in free]
    item = {"type": "object", "properties": fields, "required": list(fields)}
    return {"type": "object", "required": ["items"], "properties": {
        "items": {"type": "array", "maxItems": part.limit, "items": item}}}


_SYSTEM = (
    "Sen bir CV danışmanısın. Adayın numaralı satırlardan oluşan CV'sini okuyup istenen görevi yaparsın.\n"
    "KURALLAR:\n"
    "- CV başka dilde olsa bile TÜRKÇE yaz. Adaya 'sen' diye seslen (yazmışsın, kullanmışsın).\n"
    "- Her metin tek ve kısa cümle olsun, en çok 15 kelime. Övgü ve genel laf yazma.\n"
    "- Yalnız CV'de yazanlara dayan. CV'de olmayan sayı, beceri ya da sonuç yazma.\n"
    "- Yazım hatalarından söz etme.\n"
    '- Yalnız JSON döndür: {"items":[...]}'
)


def _review_blocks(blocks: list[Block]) -> list[Block]:
    """Everything except the contact header, unless the CV has no headings at all."""
    body = [b for b in blocks if b.section != "header" and b.items]
    if body:
        return body
    return [Block(b.section, b.heading, [i for i in b.items[1:]
            if not _EMAIL_RE.search(i.text) and not _URL_RE.search(i.text)]) for b in blocks]


def _prompt(blocks: list[Block]) -> tuple[str, dict[int, Item], bool]:
    """(numbered CV, the lines the model saw, whether the CV was cut)."""
    lines, seen, size = [], {}, 0
    for block in blocks:
        lines.append(f"\n[{block.heading or 'CV'}]")
        for item in block.items:
            size += len(item.text) + 6
            if size > MAX_CV_CHARS:
                return "\n".join(lines), seen, True
            lines.append(f"{item.id}. {item.text}")
            seen[item.id] = item
    return "\n".join(lines), seen, False


def _clean(value) -> str:
    if not isinstance(value, str):
        return ""
    # The local model often breaks vowel harmony: "belirtmişsın" -> "belirtmişsin".
    return re.sub(r"\s+", " ", value).strip().replace("mişsın", "mişsin").replace("müşsın", "müşsün")


def _grounded(text: str, cv_text: str) -> bool:
    return bool(text) and not _numbers(text) - _numbers(cv_text) and not _skills(text) - _skills(cv_text)


def _same_line(copy: str, item: Item) -> bool:
    """Small models comment on one line and give another's number; the copied words tell."""
    words = re.findall(r"\w+", _fold(copy))[:5]
    start = re.findall(r"\w+", _fold(item.text))[:7]
    return bool(words) and sum(w in start for w in words) >= 0.6 * len(words)


def _pickable(seen: dict[int, Item], used: set[int]) -> list[Item]:
    """Prose lines not commented on yet (any line if the CV has no prose)."""
    prose = [i for i in seen.values() if i.editable] or list(seen.values())
    return [i for i in prose if i.id not in used]


def _check(part: Part, rows, seen: dict[int, Item], used: set[int], cv_text: str) -> tuple[list[dict], int]:
    """(entries that can be traced to the CV, number dropped). Marks their lines as used."""
    entries, dropped = [], 0
    allowed = {i.id for i in _pickable(seen, used)}
    for row in (rows if isinstance(rows, list) else [])[:part.limit]:
        row = row if isinstance(row, dict) else {}
        entry = {f: _clean(row.get(f)) for f in part.fields if f not in ("copy", "line")}
        ok = all(_grounded(v, cv_text) for v in entry.values())
        if "line" in part.fields:
            line = row.get("line")
            item = seen.get(line) if isinstance(line, int) else None
            ok = ok and item is not None and _same_line(_clean(row.get("copy")), item) and item.id in allowed
            if ok:
                allowed.discard(item.id)
                used.add(item.id)
                entry = {"id": item.id, "line": item.text, **entry}
        if ok:
            entries.append(entry)
        else:
            dropped += 1
    return entries, dropped


def _parse(reply: str):
    """The model's list of items; None if the reply isn't usable JSON."""
    try:
        data = json.loads(reply[reply.find("{"):reply.rfind("}") + 1])
    except ValueError:
        return None
    return data.get("items") if isinstance(data, dict) else None


def _ask(provider: str, part: Part, user: str, free: list[Item]) -> str:
    if provider == "openrouter":
        from .llm_generator import _openrouter
        return _openrouter(_SYSTEM, user, 45)
    return improver._ask_ollama(_SYSTEM, user, _schema(part, free), MAX_TOKENS)


def advise(blocks: list[Block], cv_text: str, engine: str = "local") -> Iterator[dict]:
    """Yield events: start, one `part` per model call, done. Raises NoProvider."""
    status = improver.provider_status(engine)
    if status["provider"] == "none":
        raise NoProvider(status["hint"])
    provider = status["provider"]
    cv, seen, cut = _prompt(_review_blocks(blocks))
    yield {"type": "start", "cut": cut, **status}

    used: set[int] = set()
    parts = list(PARTS) if seen else []
    while parts:
        part = parts[0]
        free = _pickable(seen, used)
        if "line" in part.fields and not free:
            parts.pop(0)
            yield {"type": "part", "key": part.key, "items": [], "dropped": 0, "error": ""}
            continue
        # The CV comes first so that Ollama can reuse its work on it for the next part.
        user = f"CV:{cv}\n\nGÖREV: {part.task}"
        if used and "line" in part.fields:
            user += "\nŞu satırları seçme: " + ", ".join(map(str, sorted(used)))
        vague = [str(i.id) for i in seen.values() if i.editable and not _numbers(i.text) and not _skills(i.text)]
        if vague and part.key == "improvements":
            # Lines with neither a number nor a skill are the usual weak spots; small models overlook them.
            user += "\nÖnce şu satırlara bak: " + ", ".join(vague[:4])
        event = {"type": "part", "key": part.key, "items": [], "dropped": 0, "error": ""}
        try:
            rows = _parse(_ask(provider, part, user, free))
            if rows is None:
                event["error"] = "Model geçerli bir yanıt vermedi."
            else:
                event["items"], event["dropped"] = _check(part, rows, seen, used, cv_text)
        except Exception as exc:
            if provider == "openrouter" and improver._local_status()["provider"] == "ollama":
                provider = "ollama"      # same part again, on this computer
                yield {"type": "fallback", "reason": str(exc) or type(exc).__name__}
                continue
            detail = str(exc) if provider == "openrouter" else type(exc).__name__
            event["error"] = f"Model yanıt vermedi ({detail})."
        parts.pop(0)
        yield event
    yield {"type": "done"}
