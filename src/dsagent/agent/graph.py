"""LangGraph orchestration.

    guard -> route (our fine-tuned model) -> retrieve (tool chosen by the route)
          -> compose (LLM if configured, else extractive) -> verify (numeric grounding)
          -> approval (human-in-the-loop for state-changing AT commands) -> END

Dependencies are injected (see Deps) so tests can run the full graph with fakes.
"""
from __future__ import annotations

import operator
import re
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from dsagent.agent.guardrails import is_injection, ungrounded_numbers
from dsagent.config import ROUTER_MIN_CONFIDENCE
from dsagent.retrieval.hybrid import tokenize
from dsagent.tools.at_commands import STATE_CHANGING, find_commands_in_text

DOC_TITLES = {
    "esp32_datasheet": "ESP32 datasheet",
    "stm32f407_datasheet": "STM32F407 datasheet",
    "esp_at_guide": "ESP-AT guide",
}
REFUSAL = ("I can only answer questions about the indexed documents: the ESP32 and STM32F407 "
           "datasheets and the ESP-AT command guide.")


class AgentState(TypedDict, total=False):
    query: str
    route: str
    confidence: float
    hits: list[dict]
    at_commands: list[dict]
    answer: str
    citations: list[dict]
    status: str            # answered | refused | rejected
    grounded: bool
    used_llm: bool
    approval: str
    trace: Annotated[list[str], operator.add]


@dataclass
class Deps:
    route: Callable[[str], Any]                       # text -> RouteDecision
    search: Callable[..., list]                       # (query, k=, scope=) -> list[Hit]
    find_at: Callable[[str, int], list]               # (query, k) -> list[(ATCommand, score)]
    llm: Callable[[str, list[dict]], dict] | None = None


def _hit_dict(h) -> dict:
    return {"doc_id": h.doc_id, "page": h.page, "section": h.section, "text": h.text, "score": h.score}


def _best_window(text: str, query: str, lines_per_window: int = 8, width: int = 480) -> str:
    """The most query-relevant run of lines in a chunk (by token overlap)."""
    q = set(tokenize(query))
    lines = text.splitlines() or [text]
    best, best_score = "\n".join(lines[:lines_per_window])[:width], -1
    for i in range(len(lines)):
        window = "\n".join(lines[i:i + lines_per_window])[:width]
        score = len(q & set(tokenize(window)))
        if score > best_score:
            best, best_score = window, score
    return best.strip()


def _command_excerpt(text: str, width: int = 520) -> str:
    """Prefer the form that does the task (Set, then Execute), then the read-only Query form."""
    for form in ("Set Command", "Execute Command", "Query Command"):
        start = text.find(form)
        if start >= 0:
            return text[start:start + width].strip()
    return text[:width].strip()


def _citation(doc_id: str, page: int, section: str = "") -> dict:
    return {"doc_id": doc_id, "title": DOC_TITLES.get(doc_id, doc_id), "page": page, "section": section}


def extractive_answer(state: AgentState) -> tuple[str, list[dict]]:
    """Answer by quoting the most relevant source text, with page citations. Never invents."""
    q = state["query"]
    parts: list[str] = []
    cites: list[dict] = []
    ats = state.get("at_commands") or []
    if ats:
        top = ats[0]
        parts.append(f"{top['command']}: {top['title']} (ESP-AT guide p.{top['page']})\n{_command_excerpt(top['text'])}")
        cites.append(_citation("esp_at_guide", top["page"], top["command"]))
        others = ", ".join(f"{a['command']} (p.{a['page']})" for a in ats[1:3])
        if others:
            parts.append(f"Related commands: {others}")
    else:
        for h in (state.get("hits") or [])[:2]:
            parts.append(f"From the {DOC_TITLES.get(h['doc_id'], h['doc_id'])}, p.{h['page']}"
                         f"{' (' + h['section'] + ')' if h['section'] else ''}:\n{_best_window(h['text'], q)}")
            cites.append(_citation(h["doc_id"], h["page"], h["section"]))
    if not parts:
        return "I could not find this in the indexed documents.", []
    return "\n\n".join(parts), cites


def build_graph(deps: Deps):
    def guard(state: AgentState) -> dict:
        if is_injection(state["query"]):
            return {"status": "refused", "answer": REFUSAL, "trace": ["guard: blocked instruction-override attempt"]}
        return {"trace": ["guard: ok"]}

    def route_node(state: AgentState) -> dict:
        d = deps.route(state["query"])
        route, note = d.route, f"router: {d.route} ({d.confidence:.2f}, {d.source})"
        if route == "out_of_scope":
            return {"route": route, "confidence": d.confidence, "status": "refused", "answer": REFUSAL,
                    "trace": [note, "refused: out of scope"]}
        if d.confidence < ROUTER_MIN_CONFIDENCE:
            route, note = "doc_search", note + f" -> low confidence, broad search"
        return {"route": route, "confidence": d.confidence, "trace": [note]}

    def retrieve(state: AgentState) -> dict:
        q, route = state["query"], state["route"]
        if route == "at_command":
            found = deps.find_at(q, 3)
            ats = [{"command": c.command, "title": c.title, "page": c.page, "text": c.text, "score": s}
                   for c, s in found]
            hits = [_hit_dict(h) for h in deps.search(q, k=4, scope="at_command")]
            return {"at_commands": ats, "hits": hits,
                    "trace": [f"tool: AT finder -> {[a['command'] for a in ats]}"]}
        hits = [_hit_dict(h) for h in deps.search(q, k=5, scope=route)]
        return {"hits": hits, "at_commands": [],
                "trace": [f"tool: hybrid search scope={route} -> {[(h['doc_id'], h['page']) for h in hits[:3]]}"]}

    def compose(state: AgentState) -> dict:
        if deps.llm is None:
            answer, cites = extractive_answer(state)
            return {"answer": answer, "citations": cites, "used_llm": False, "trace": ["compose: extractive"]}
        passages = [{"doc_id": "esp_at_guide", "page": a["page"], "section": a["command"], "text": a["text"]}
                    for a in state.get("at_commands") or []] + (state.get("hits") or [])
        passages = passages[:6]
        res = deps.llm(state["query"], passages)
        cites = [_citation(passages[i - 1]["doc_id"], passages[i - 1]["page"], passages[i - 1].get("section", ""))
                 for i in res["citations"]]
        return {"answer": res["answer"], "citations": cites, "used_llm": True,
                "trace": [f"compose: LLM, {len(cites)} citations"]}

    def verify(state: AgentState) -> dict:
        if not state.get("used_llm"):
            return {"grounded": True, "trace": ["verify: extractive answer quotes its sources"]}
        cited_pages = {(c["doc_id"], c["page"]) for c in state.get("citations") or []}
        sources = [h["text"] for h in state.get("hits") or [] if (h["doc_id"], h["page"]) in cited_pages]
        sources += [a["text"] for a in state.get("at_commands") or [] if ("esp_at_guide", a["page"]) in cited_pages]
        missing = ungrounded_numbers(state.get("answer", ""), sources)
        if not state.get("citations") or missing:
            answer, cites = extractive_answer(state)
            why = "no citations" if not state.get("citations") else f"ungrounded numbers {missing}"
            return {"answer": answer, "citations": cites, "grounded": False, "used_llm": False,
                    "trace": [f"verify: rejected LLM answer ({why}); fell back to extractive"]}
        return {"grounded": True, "trace": ["verify: every number in the answer appears in a cited source"]}

    def approval(state: AgentState) -> dict:
        if state.get("route") != "at_command":
            return {"status": "answered", "trace": ["approval: not needed"]}
        mentioned = set(find_commands_in_text(state.get("answer", "")))
        top = (state.get("at_commands") or [{}])[0].get("command")
        risky = sorted((mentioned | ({top} if top else set())) & STATE_CHANGING)
        if not risky:
            return {"status": "answered", "trace": ["approval: read-only commands, not needed"]}
        decision = interrupt({
            "type": "approval",
            "commands": risky,
            "message": "These commands change persistent module settings. Approve sharing the ready-to-run sequence?",
        })
        if str(decision).lower().startswith("approve"):
            return {"status": "answered", "approval": "approved", "trace": [f"approval: approved {risky}"]}
        # Only suggest "AT+X?" where the manual defines a Query Command; e.g. AT+RESTORE has none.
        definitions = {a["command"]: a["text"] for a in state.get("at_commands") or []}
        notes = [f"{c}? (read-only query form)" if "Query Command" in definitions.get(c, "")
                 else f"{c} has no read-only form" for c in risky]
        return {"status": "rejected", "approval": "rejected",
                "answer": "Not approved. " + "; ".join(notes) + ". Review the cited pages before changing settings.",
                "trace": [f"approval: rejected {risky}"]}

    def after_guard(state: AgentState) -> str:
        return END if state.get("status") == "refused" else "route"

    g = StateGraph(AgentState)
    g.add_node("guard", guard)
    g.add_node("route", route_node)
    g.add_node("retrieve", retrieve)
    g.add_node("compose", compose)
    g.add_node("verify", verify)
    g.add_node("approval", approval)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, {END: END, "route": "route"})
    g.add_conditional_edges("route", lambda s: END if s.get("status") == "refused" else "retrieve",
                            {END: END, "retrieve": "retrieve"})
    g.add_edge("retrieve", "compose")
    g.add_edge("compose", "verify")
    g.add_edge("verify", "approval")
    g.add_edge("approval", END)
    return g.compile(checkpointer=InMemorySaver())


def default_deps() -> Deps:
    from dsagent.agent.llm import llm_available, synthesize
    from dsagent.config import PROCESSED_DIR
    from dsagent.retrieval.hybrid import HybridIndex
    from dsagent.router.model import route
    from dsagent.tools.at_commands import ATFinder

    index = HybridIndex.load()
    finder = ATFinder.load(PROCESSED_DIR)
    return Deps(route=route, search=index.search, find_at=finder.find,
                llm=synthesize if llm_available() else None)


class Agent:
    """Thin runner around the compiled graph: ask, then resume after a human decision."""

    def __init__(self, deps: Deps | None = None):
        self.graph = build_graph(deps or default_deps())

    def ask(self, query: str, thread_id: str | None = None) -> dict:
        thread_id = thread_id or uuid.uuid4().hex
        out = self.graph.invoke({"query": query, "trace": []}, {"configurable": {"thread_id": thread_id}})
        return self._result(out, thread_id)

    def resume(self, thread_id: str, decision: str) -> dict:
        out = self.graph.invoke(Command(resume=decision), {"configurable": {"thread_id": thread_id}})
        return self._result(out, thread_id)

    @staticmethod
    def _result(out: dict, thread_id: str) -> dict:
        base = {"thread_id": thread_id, "route": out.get("route"), "confidence": out.get("confidence"),
                "trace": out.get("trace", [])}
        if out.get("__interrupt__"):
            pending = out["__interrupt__"][0].value
            return {**base, "status": "needs_approval", "pending": pending,
                    "answer": None, "citations": out.get("citations", [])}
        return {**base, "status": out.get("status", "answered"), "answer": out.get("answer"),
                "citations": out.get("citations", []), "grounded": out.get("grounded")}
