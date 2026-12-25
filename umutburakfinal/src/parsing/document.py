"""Plain CV text -> editable document (sections made of items).

The improver rewrites one item at a time and the UI shows a before/after per
item, so the text has to be split into units that are safe to rewrite. PDF
extraction breaks one bullet over several physical lines; those are joined
back together here. Anything that carries facts rather than prose (contact
lines, dates, employer names, skill lists) is marked as not editable.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .cv_parser import _BULLET_RE, _DATE_RE, _EMAIL_RE, _URL_RE, _heading_of

EDITABLE_SECTIONS = {"summary", "experience", "projects"}
MIN_WORDS = 4          # shorter lines are titles/employers, not prose
WRAP_LENGTH = 60       # a line at least this long probably wrapped onto the next


@dataclass
class Item:
    id: int
    text: str
    bullet: bool = False
    editable: bool = False


@dataclass
class Block:
    section: str            # "header" for everything above the first heading
    heading: str            # heading as written in the CV
    items: list[Item] = field(default_factory=list)


def _continues(previous: str, line: str, in_bullet: bool) -> bool:
    """True if `line` is the wrapped tail of `previous`."""
    if len(previous) < WRAP_LENGTH or previous.endswith((".", "!", "?", ":")) or _DATE_RE.search(line):
        return False
    return in_bullet or line[:1].islower()


def _is_prose(text: str, section: str, bullet: bool) -> bool:
    if section not in EDITABLE_SECTIONS or len(text.split()) < MIN_WORDS:
        return False
    if _EMAIL_RE.search(text) or _URL_RE.search(text):
        return False
    # "Backend Developer - Acme (2021 - 2023)" is a fact line, not prose.
    return bullet or section == "summary" or not _DATE_RE.search(text)


def to_blocks(text: str) -> list[Block]:
    blocks = [Block("header", "")]
    last_line = ""       # last physical line, to judge wrapping
    for raw in text.replace("\r\n", "\n").splitlines():
        line = raw.strip()
        if not line:
            last_line = ""
            continue
        heading = _heading_of(line)
        if heading:
            blocks.append(Block(heading, line.strip(":•-–*# ").strip()))
            last_line = ""
            continue
        block = blocks[-1]
        is_bullet = bool(_BULLET_RE.match(raw))
        body = _BULLET_RE.sub("", raw).strip()
        previous = block.items[-1] if block.items else None
        joins_summary = block.section == "summary" and last_line
        if previous and not is_bullet and last_line and (
            joins_summary or _continues(last_line, body, previous.bullet)
        ):
            previous.text = f"{previous.text} {body}"
        else:
            block.items.append(Item(0, body, is_bullet))
        last_line = body

    blocks = [b for b in blocks if b.items or b.heading]
    for index, (block, item) in enumerate((b, i) for b in blocks for i in b.items):
        item.id = index
        item.editable = _is_prose(item.text, block.section, item.bullet)
    return blocks


def blocks_to_dicts(blocks: list[Block]) -> list[dict]:
    return [asdict(b) for b in blocks]
