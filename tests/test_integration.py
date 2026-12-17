"""Runs against the real index and trained router; skipped until `make build train` has run."""
import pytest

from dsagent.config import PROCESSED_DIR, ROUTER_DIR

pytestmark = pytest.mark.skipif(
    not (PROCESSED_DIR / "embeddings.npy").exists() or not (ROUTER_DIR / "labels.json").exists(),
    reason="index or router not built",
)


def test_router_model_routes_clear_cases():
    from dsagent.router.model import route
    assert route("How do I open a TCP connection with ESP-AT?").route == "at_command"
    assert route("tell me a joke about cats").route == "out_of_scope"


def test_agent_answers_esp32_supply_voltage():
    from dsagent.agent.graph import Agent
    r = Agent().ask("What supply voltage should I use for the ESP32?")
    assert r["status"] == "answered"
    assert any(c["doc_id"] == "esp32_datasheet" and c["page"] in (19, 51) for c in r["citations"])
