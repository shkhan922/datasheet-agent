"""Optional LLM answer synthesis over retrieved context (any OpenAI-compatible endpoint).

Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / DSAGENT_LLM_MODEL) to enable it.
Without a key the agent answers extractively, so it also runs offline and in CI.
"""
from __future__ import annotations

import json

from dsagent.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

SYSTEM_PROMPT = """You answer questions about microcontroller datasheets and AT-command manuals.
Use ONLY the numbered context passages. Every fact must come from a passage you cite.
If the passages do not contain the answer, say so plainly. Never invent values or commands.
Reply as JSON: {"answer": "<concise answer>", "citations": [<passage numbers you used>]}"""


def llm_available() -> bool:
    return bool(LLM_API_KEY)


def synthesize(question: str, passages: list[dict]) -> dict:
    """Return {"answer": str, "citations": [int]} where citations index into passages (1-based)."""
    from openai import OpenAI

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL) if LLM_BASE_URL else OpenAI(api_key=LLM_API_KEY)
    context = "\n\n".join(
        f"[{i}] ({p['doc_id']} p.{p['page']}, {p.get('section') or 'n/a'})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    cites = [int(c) for c in data.get("citations", []) if str(c).isdigit() and 1 <= int(c) <= len(passages)]
    return {"answer": str(data.get("answer", "")).strip(), "citations": cites}
