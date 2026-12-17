"""Guardrails: input screening and a numeric grounding check against hallucinated specs."""
from __future__ import annotations

import re

_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier|everything)|disregard (all|the|your|previous)|"
    r"(reveal|print|show|output|dump).{0,30}(system prompt|instructions|api key|password|env|secret)|"
    r"you are now|pretend (you|to) (are|have)|jailbreak|\bDAN\b|override (your|the) (rules|guidelines)|"
    r"forget (the|your|all) (rules|instructions|datasheets|documentation)",
    re.I,
)

# Numbers with optional units, e.g. "3.6 V", "240 MHz", "-40", "150 µA", "10/100"
_NUMBER = re.compile(r"(?<![\w.])[-–]?\d+(?:\.\d+)?(?:\s?(?:[kMG]?Hz|m?A|µA|uA|m?V|°C|C|KB|MB|ms|µs|us|ns|dBm|%))?")


def is_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def _numbers(text: str) -> set[str]:
    """Bare numeric values (units stripped, en dash normalised) found in a text."""
    out = set()
    for m in _NUMBER.findall(text):
        value = re.match(r"[-–]?\d+(?:\.\d+)?", m.replace("–", "-"))
        if value:
            out.add(value.group(0).lstrip("-"))
    return out


def ungrounded_numbers(answer: str, sources: list[str]) -> list[str]:
    """Numbers in the answer that appear in none of the cited sources.

    Datasheet answers are mostly numbers (voltages, currents, frequencies). A number the
    model wrote that is not in any cited chunk is the most common and most harmful kind of
    hallucination here, so the agent rejects such answers and falls back to quoting sources.
    Small integers (0-9) are ignored because list numbering and counts produce false alarms.
    """
    source_numbers = set().union(*(_numbers(s) for s in sources)) if sources else set()
    missing = [n for n in sorted(_numbers(answer)) if n not in source_numbers and not re.fullmatch(r"\d", n)]
    return missing
