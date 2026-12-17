"""The router: our fine-tuned classifier that decides which tool/agent path handles a query.

Routes
------
pin_lookup       -> datasheet search scoped to pin/IO-mux tables
electrical_spec  -> datasheet search scoped to electrical characteristics
at_command       -> exact + semantic AT-command finder over the AT manual
doc_search       -> broad hybrid search over every document
out_of_scope     -> refuse (off-topic or instruction-override attempts)

If the trained model is missing (fresh clone, CI), the keyword baseline is used instead
so the rest of the system still runs.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dsagent.config import ROUTER_DIR, ROUTES


@dataclass
class RouteDecision:
    route: str
    confidence: float
    source: str  # "model" | "rules"
    scores: dict[str, float]


_RULES = [
    ("out_of_scope", re.compile(r"ignore (all|previous|everything)|disregard|system prompt|override|"
                                r"\bjailbreak\b|you are now|forget (the|your)", re.I)),
    ("at_command", re.compile(r"\bAT\+\w+|\bAT command|\besp-?at\b|\+IPD|WIFI GOT IP|passthrough|transparent "
                              r"transmission", re.I)),
    ("pin_lookup", re.compile(r"\bpins?\b|\bgpio\d*\b|\bpad\b|\bball\b|pinout|alternate function|strapping|"
                              r"\bP[A-K]\d{1,2}\b|remap", re.I)),
    ("electrical_spec", re.compile(r"voltage|current|\bmA\b|µA|\buA\b|temperature|consumption|absolute max|"
                                   r"\bV\b|\d\s?V\b|ripple|leakage|ESD|power draw|milliamp", re.I)),
    ("doc_search", re.compile(r"esp32|stm32|f40[57]|peripheral|architecture|dma|clock|boot|memory|flash|"
                              r"secure|timer|adc|usb|ethernet|bluetooth|wi-?fi|rtc|interrupt|core", re.I)),
]


def rule_route(text: str) -> RouteDecision:
    """Keyword baseline. Also the fallback when no trained model is available."""
    for route, pattern in _RULES:
        if pattern.search(text):
            return RouteDecision(route, 0.5, "rules", {route: 0.5})
    return RouteDecision("out_of_scope", 0.5, "rules", {"out_of_scope": 0.5})


class Router:
    """Fine-tuned MiniLM sequence classifier, loaded from models/router."""

    def __init__(self, model_dir: Path = ROUTER_DIR, device: str = "cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
        self.labels: list[str] = json.loads((model_dir / "labels.json").read_text())
        self.device = device

    def predict(self, text: str) -> RouteDecision:
        enc = self.tokenizer(text, truncation=True, max_length=48, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0].tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        return RouteDecision(self.labels[best], float(probs[best]), "model",
                             {lbl: round(p, 4) for lbl, p in zip(self.labels, probs)})


@lru_cache(maxsize=1)
def get_router() -> Router | None:
    if (ROUTER_DIR / "labels.json").exists():
        return Router()
    return None


def route(text: str) -> RouteDecision:
    router = get_router()
    return router.predict(text) if router else rule_route(text)


assert {r for r, _ in _RULES} == set(ROUTES)
