"""Split pages into overlapping chunks that keep their page number and section label."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from dsagent.config import CHUNK_CHARS, CHUNK_OVERLAP
from dsagent.ingest.parse import Page

# "4.2 Electrical Characteristics", "3.2.3", "AT+CWMODE: Query/Set the Wi-Fi Mode"
_UNIT = r"(?:[kMG]?Hz|m?A|µA|uA|m?V|mW|W|°C|ns|µs|us|ms|dBm?|KB|MB|Mbps|kbps|bit|bits)\b"
# "4.2 Electrical Characteristics" or "4 Electrical Characteristics"; never table rows
# such as "84 MHz)", "49 GND" or "14 C10 23".
_NUMBERED_HEADING = re.compile(
    rf"^(?:\d+(?:\.\d+){{1,3}}\.?|\d{{1,2}})\s+(?!{_UNIT})[A-Z][a-z]{{2,}}[\w /&(),+-]{{0,80}}$"
)
_SECTION_NUMBER = re.compile(r"^\d+(\.\d+){1,3}$")
_TITLE_LINE = re.compile(rf"^(?!{_UNIT})[A-Z][A-Za-z][\w /&(),+:-]{{2,80}}$")
_AT_HEADING = re.compile(r"^AT\+[A-Z0-9_]+\s*:\s*\S.{2,100}$")


@dataclass
class Chunk:
    id: str
    doc_id: str
    kind: str      # datasheet | at_manual
    page: int
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _is_heading(line: str) -> bool:
    return bool(_NUMBERED_HEADING.match(line) or _AT_HEADING.match(line))


def chunk_pages(pages: list[Page], kind: str,
                size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Greedy line-packing chunker.

    Chunks never cross a page boundary, so every chunk cites exactly one page. The section
    label is the most recent heading seen (tracked across pages), which helps both the
    lexical index and the human reading a citation.
    """
    chunks: list[Chunk] = []
    section = ""
    for pg in pages:
        lines = [ln for ln in pg.text.splitlines() if ln.strip()]
        buf: list[str] = []
        buf_len = 0
        chunk_section = section

        def flush() -> None:
            nonlocal buf, buf_len, chunk_section
            text = "\n".join(buf).strip()
            if len(text) >= 40:
                cid = f"{pg.doc_id}:p{pg.page}:c{sum(1 for c in chunks if c.doc_id == pg.doc_id and c.page == pg.page)}"
                chunks.append(Chunk(cid, pg.doc_id, kind, pg.page, chunk_section, text))
            # carry an overlap tail (whole lines) into the next chunk
            tail: list[str] = []
            tail_len = 0
            for ln in reversed(buf):
                if tail_len + len(ln) > overlap:
                    break
                tail.insert(0, ln)
                tail_len += len(ln) + 1
            buf, buf_len = tail, tail_len
            chunk_section = section

        after_number = False
        for ln in lines:
            if _SECTION_NUMBER.match(ln):
                after_number = True  # bare "3.2.3" line: the next line is the heading text
                continue
            is_heading = _is_heading(ln) or (after_number and _TITLE_LINE.match(ln) is not None)
            after_number = False
            if is_heading:
                section = ln[:120]
                if buf_len > size * 0.5:
                    flush()
                chunk_section = section if not buf else chunk_section
            buf.append(ln)
            buf_len += len(ln) + 1
            if buf_len >= size:
                flush()
        if buf:
            # flush whatever remains on the page (without carrying overlap past the page)
            text = "\n".join(buf).strip()
            if len(text) >= 40:
                cid = f"{pg.doc_id}:p{pg.page}:c{sum(1 for c in chunks if c.doc_id == pg.doc_id and c.page == pg.page)}"
                chunks.append(Chunk(cid, pg.doc_id, kind, pg.page, chunk_section, text))
    return chunks
