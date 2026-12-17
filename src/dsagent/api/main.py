"""FastAPI service.

    uvicorn dsagent.api.main:app --port 8000

POST /ask      {"query": "..."}                      -> answer, or status "needs_approval"
POST /approve  {"thread_id": "...", "decision": "approve" | "reject"}
GET  /route?q=...                                    -> router decision (debugging)
GET  /health
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dsagent.agent.graph import Agent
from dsagent.router.model import route

app = FastAPI(title="Datasheet Agent", version="0.1.0",
              description="RAG over embedded datasheets and AT manuals, orchestrated by a custom-trained router.")


@lru_cache(maxsize=1)
def agent() -> Agent:
    return Agent()


class AskRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    thread_id: str | None = None


class ApproveRequest(BaseModel):
    thread_id: str
    decision: Literal["approve", "reject"]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/route")
def route_query(q: str) -> dict:
    d = route(q)
    return {"route": d.route, "confidence": d.confidence, "source": d.source, "scores": d.scores}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return agent().ask(req.query, req.thread_id)


@app.post("/approve")
def approve(req: ApproveRequest) -> dict:
    try:
        return agent().resume(req.thread_id, req.decision)
    except Exception as exc:  # unknown thread or nothing pending
        raise HTTPException(status_code=404, detail=f"No pending approval for this thread: {exc}") from exc
