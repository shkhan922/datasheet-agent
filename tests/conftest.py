from dataclasses import dataclass

import pytest

from dsagent.agent.graph import Agent, Deps
from dsagent.router.model import RouteDecision
from dsagent.tools.at_commands import ATCommand


@dataclass
class FakeHit:
    doc_id: str
    page: int
    section: str
    text: str
    score: float = 1.0


def fake_route(text: str) -> RouteDecision:
    t = text.lower()
    if "wifi" in t or "wi-fi" in t or "at+" in t:
        return RouteDecision("at_command", 0.97, "fake", {})
    if "weather" in t:
        return RouteDecision("out_of_scope", 0.95, "fake", {})
    if "vague" in t:
        return RouteDecision("pin_lookup", 0.30, "fake", {})
    return RouteDecision("electrical_spec", 0.96, "fake", {})


def fake_search(query, k=5, scope=None, **_):
    return [FakeHit("esp32_datasheet", 19, "Chip Power-up and Reset",
                    "Notes on power supply:\nThe operating voltage of ESP32 ranges from 2.3 V to 3.6 V.")][:k]


def fake_find_at(query, k=3):
    cmd = ATCommand("AT+CWJAP", "Connect to an AP", 65,
                    "AT+CWJAP: Connect to an AP\nQuery Command\nAT+CWJAP?\nSet Command\nAT+CWJAP=<ssid>,<pwd>")
    return [(cmd, 0.9)][:k]


@pytest.fixture
def make_agent():
    def _make(llm=None):
        return Agent(Deps(route=fake_route, search=fake_search, find_at=fake_find_at, llm=llm))
    return _make
