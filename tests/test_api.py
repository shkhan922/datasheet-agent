from fastapi.testclient import TestClient

import dsagent.api.main as api


def test_ask_and_approve_flow(make_agent, monkeypatch):
    fake = make_agent()
    monkeypatch.setattr(api, "agent", lambda: fake)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/ask", json={"query": "how do I join wifi?"}).json()
    assert r["status"] == "needs_approval"
    done = client.post("/approve", json={"thread_id": r["thread_id"], "decision": "approve"}).json()
    assert done["status"] == "answered"
