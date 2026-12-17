"""MCP server: exposes the agent's tools to MCP clients (Claude Desktop, Claude Code, Cursor).

    python -m dsagent.mcp_server          # stdio transport

Tools: ask, search_docs, find_at_command, route_query.
State-changing AT sequences are never auto-approved over MCP: `ask` returns the pending
approval so the human in the MCP client decides.
"""
from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

server = MCPServer(
    name="datasheet-agent",
    instructions="Answers questions about the ESP32 and STM32F407 datasheets and the ESP-AT command guide, "
                 "with page citations. Use route_query to see how a question would be handled.",
)


@lru_cache(maxsize=1)
def _agent():
    from dsagent.agent.graph import Agent
    return Agent()


@lru_cache(maxsize=1)
def _index():
    from dsagent.retrieval.hybrid import HybridIndex
    return HybridIndex.load()


@lru_cache(maxsize=1)
def _finder():
    from dsagent.config import PROCESSED_DIR
    from dsagent.tools.at_commands import ATFinder
    return ATFinder.load(PROCESSED_DIR)


@server.tool()
def ask(question: str) -> dict:
    """Answer a datasheet or AT-command question with page citations (may return needs_approval)."""
    return _agent().ask(question)


@server.tool()
def search_docs(query: str, k: int = 5, scope: str = "doc_search") -> list[dict]:
    """Hybrid search. scope: doc_search | pin_lookup | electrical_spec | at_command."""
    return [{"doc_id": h.doc_id, "page": h.page, "section": h.section, "text": h.text[:800]}
            for h in _index().search(query, k=k, scope=scope)]


@server.tool()
def find_at_command(task: str, k: int = 3) -> list[dict]:
    """Find ESP-AT commands for a task described in plain English."""
    return [{"command": c.command, "title": c.title, "page": c.page, "score": round(s, 3)}
            for c, s in _finder().find(task, k=k)]


@server.tool()
def route_query(question: str) -> dict:
    """Show which route our fine-tuned router picks for a question, with class probabilities."""
    from dsagent.router.model import route
    d = route(question)
    return {"route": d.route, "confidence": d.confidence, "source": d.source, "scores": d.scores}


if __name__ == "__main__":
    server.run(transport="stdio")
