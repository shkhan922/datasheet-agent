"""Exact AT-command index built from the AT manual (a tool the router can send queries to)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from dsagent.ingest.parse import Page

_AT_HEADING = re.compile(r"^(AT\+[A-Z0-9_]+)\s*:\s*(\S.{2,100})$")
_AT_TOKEN = re.compile(r"\bAT\+[A-Z0-9_]+\b", re.IGNORECASE)
_DEFINITION_MARK = re.compile(r"(Query|Set|Execute|Test) Command")

# Commands that change persistent device state. The agent asks a human before handing
# these out as a ready-to-run sequence.
STATE_CHANGING = {
    "AT+RESTORE", "AT+UART_DEF", "AT+SYSFLASH", "AT+CIUPDATE", "AT+SYSSTORE", "AT+CWMODE",
    "AT+CWJAP", "AT+CWSAP", "AT+SAVETRANSLINK", "AT+SYSMFG", "AT+FACTPLCP", "AT+RFPOWER",
    "AT+CWDHCPS", "AT+CIPSTAMAC", "AT+CIPAPMAC", "AT+CWHOSTNAME", "AT+SYSFLASHMAP",
}


@dataclass
class ATCommand:
    command: str
    title: str
    page: int
    text: str


def build_at_index(pages: list[Page], max_chars: int = 2500) -> dict[str, ATCommand]:
    """Map each command (e.g. AT+CWMODE) to its title, page and definition text.

    The table of contents repeats every heading, so for each command we keep the occurrence
    whose following text contains "Query/Set/Execute/Test Command", i.e. the real definition.
    The definition runs from the heading to the next command heading, possibly across pages.
    """
    occurrences: dict[str, list[ATCommand]] = {}
    current: ATCommand | None = None
    for pg in pages:
        for ln in pg.text.splitlines():
            m = _AT_HEADING.match(ln)
            if m:
                cmd = m.group(1).upper()
                title = re.sub(r"(\s*\.){2,}\s*\d*$", "", m.group(2)).strip()
                current = ATCommand(cmd, title, pg.page, ln)
                occurrences.setdefault(cmd, []).append(current)
                continue
            if current is not None and len(current.text) < max_chars:
                current.text += "\n" + ln

    index: dict[str, ATCommand] = {}
    for cmd, occ in occurrences.items():
        defs = [o for o in occ if _DEFINITION_MARK.search(o.text[:600])]
        index[cmd] = defs[0] if defs else occ[-1]
    return index


def save_at_index(index: dict[str, ATCommand], path: Path) -> None:
    path.write_text(json.dumps({k: asdict(v) for k, v in index.items()}, indent=1))


def load_at_index(path: Path) -> dict[str, ATCommand]:
    data = json.loads(path.read_text())
    return {k: ATCommand(**v) for k, v in data.items()}


def find_commands_in_text(text: str) -> list[str]:
    return sorted({t.upper() for t in _AT_TOKEN.findall(text)})


class ATFinder:
    """Find the right AT command for a question.

    Exact command tokens in the question win (e.g. "what does AT+CWJAP return?"); otherwise
    the question is matched semantically against every command's title and definition.
    """

    def __init__(self, index: dict[str, ATCommand], embeddings):
        import numpy as np
        self.index = index
        self.commands = list(index)
        self.emb = np.asarray(embeddings, dtype=np.float32)

    @staticmethod
    def passage(cmd: ATCommand) -> str:
        return f"{cmd.command}: {cmd.title}\n{cmd.text[:500]}"

    @classmethod
    def load(cls, directory: Path) -> "ATFinder":
        import numpy as np
        index = load_at_index(directory / "at_commands.json")
        return cls(index, np.load(directory / "at_embeddings.npy"))

    def find(self, query: str, k: int = 3) -> list[tuple[ATCommand, float]]:
        from dsagent.retrieval.hybrid import embed_query
        exact = [c for c in find_commands_in_text(query) if c in self.index]
        scores = self.emb @ embed_query(query)
        ranked = [self.commands[i] for i in scores.argsort()[::-1]]
        out: list[tuple[ATCommand, float]] = [(self.index[c], 1.0) for c in exact]
        for c in ranked:
            if len(out) >= k:
                break
            if c not in exact:
                out.append((self.index[c], float(scores[self.commands.index(c)])))
        return out
