"""Extract clean per-page text from vendor PDFs."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

_WS = re.compile(r"[ \t ]+")
_TOC_LEADER = re.compile(r"(\s\.){4,}")


@dataclass
class Page:
    doc_id: str
    page: int  # 1-based page number, as printed by PDF viewers
    text: str


def _clean_lines(text: str) -> list[str]:
    return [_WS.sub(" ", ln).strip() for ln in text.splitlines()]


def parse_pdf(path: Path, doc_id: str) -> list[Page]:
    """Return one Page per PDF page, with running headers/footers and TOC leaders removed.

    A line that repeats on at least 30% of pages and is 8+ characters long is treated as
    boilerplate (company name, document revision, "Submit Documentation Feedback").
    Short repeated tokens such as "I/O" or pin numbers are kept, because pin tables need them.
    """
    doc = pymupdf.open(path)
    raw = [_clean_lines(doc[i].get_text("text")) for i in range(doc.page_count)]
    counts = Counter(ln for lines in raw for ln in set(lines) if ln)
    threshold = max(3, int(0.3 * doc.page_count))
    boilerplate = {ln for ln, c in counts.items() if c >= threshold and len(ln) >= 8}

    pages: list[Page] = []
    for i, lines in enumerate(raw):
        kept = [
            ln for ln in lines
            if ln and ln not in boilerplate and not _TOC_LEADER.search(ln)
        ]
        pages.append(Page(doc_id=doc_id, page=i + 1, text="\n".join(kept)))
    return pages
