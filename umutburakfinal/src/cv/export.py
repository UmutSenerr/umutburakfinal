"""Corrected CV -> single-column DOCX that ATS parsers can read."""
from __future__ import annotations

import io


def to_docx(blocks: list[dict]) -> bytes:
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor

    doc = Document()
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Cm(1.8)
        section.left_margin = section.right_margin = Cm(2)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(3)
    for level, size in ((0, 20), (1, 12.5)):
        style = doc.styles["Title" if level == 0 else "Heading 1"]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)

    for block in blocks:
        items = block["items"]
        if block["section"] == "header":
            if items:
                doc.add_paragraph(items[0]["text"], style="Title")
                for item in items[1:]:
                    doc.add_paragraph(item["text"])
            continue
        doc.add_heading(block["heading"], level=1)
        for item in items:
            doc.add_paragraph(item["text"], style="List Bullet" if item["bullet"] else None)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
