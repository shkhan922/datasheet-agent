# Datasheet Agent

An AI assistant for embedded engineers that answers questions about microcontroller datasheets and AT-command manuals. Every answer cites its page.

It has three parts:

1. A **document pipeline** turns vendor PDFs into a hybrid search index (dense embeddings + BM25).
2. **A router model I fine-tuned** (MiniLM, 22.7 M parameters) decides how each question is handled. It sends pin, electrical-spec, AT-command and general questions to different tools, and refuses off-topic or instruction-override requests.
3. A **LangGraph agent** runs the flow: guardrails, retrieval, answer composition, a numeric grounding check against hallucinated specs, and a **human approval step** before it hands out AT commands that change device settings.

The same tools are available as a **REST API** (FastAPI) and an **MCP server**, so Claude Desktop, Claude Code or Cursor can call them.

Corpus (public vendor documents, downloaded at build time and never committed):

| Document | Pages | Chunks |
|---|---|---|
| ESP32 Series Datasheet (Espressif) | 78 | 185 |
| STM32F405/407 Datasheet (ST) | 206 | 426 |
| ESP-AT User Guide v3.4.0.0 (Espressif) | 445 | 968, plus an index of 201 AT commands |

---

## Results

All numbers below come from the scripts in this repo (`reports/*.json`) on an Apple M4.

### 1. Router: our orchestration model

The test set is 150 **hand-written** questions, 30 per route, including off-topic traps such as "write a limerick about resistors". None of them were generated from the training templates. The training set is 3,500 synthetic questions. These are first-run numbers; nothing was tuned against the test set.

| Approach | Accuracy | Macro-F1 | Latency / query (CPU) |
|---|---|---|---|
| Keyword rules | 70.0% | 0.689 | <0.1 ms |
| Zero-shot embeddings (bge-small, nearest route description) | 66.0% | 0.648 | 8.0 ms |
| Logistic regression on bge-small embeddings | 90.0% | 0.900 | 15.9 ms |
| **Fine-tuned MiniLM-L6 (deployed router)** | **88.7%** | **0.884** | **2.3 ms** |

Fine-tuning took 20.7 s on the M4 GPU (MPS). The fine-tuned model is within 1.3 points of logistic regression and about 7× faster, because it needs no separate embedding pass. That is why it is the deployed router.

Per-route F1: pin 0.92 · electrical 0.93 · AT command 0.80 · general docs 0.85 · out of scope 0.92.
**Weakest case:** AT-command questions that never say "AT" (e.g. "make the esp32 join my home wifi over serial") get routed to general search. General search also covers the AT manual, which limits the damage. The next training round targets this case and will be measured on a new dev set.

### 2. End to end: does routing improve what the agent finds?

The answer key is 30 questions with hand-verified answer pages. A "hit" means the expected page appears in the top-k results.

| Setup | hit@1 | hit@3 | hit@5 | MRR@10 | Median latency |
|---|---|---|---|---|---|
| BM25 only | 30.0% | 40.0% | 46.7% | 0.377 | 7.9 ms |
| Dense only | 33.3% | 66.7% | 73.3% | 0.507 | 7.5 ms |
| Hybrid (dense + BM25, RRF), no router | 30.0% | 63.3% | 73.3% | 0.484 | 7.4 ms |
| **Hybrid + router orchestration** | **43.3%** | **73.3%** | **80.0%** | **0.600** | 12.1 ms |
| Router + cross-encoder reranker | 36.7% | 70.0% | 73.3% | 0.527 | 223 ms |

Findings:
- Routing raises MRR from 0.484 to 0.600 (+24%) and the top-1 hit rate from 30% to 43%.
- The off-the-shelf MS MARCO reranker makes things **worse** on datasheet tables and is about 20× slower, so it is off by default. A reranker fine-tuned on datasheet text is on the roadmap.
- With only 30 questions, small gaps such as dense vs. hybrid are within noise. The answer key needs to grow before those differences can be ranked.

---

## Architecture

```mermaid
flowchart LR
    Q[Question] --> G{Guard<br/>injection filter}
    G -- blocked --> X[Refuse]
    G --> R[Router<br/>fine-tuned MiniLM]
    R -- out_of_scope --> X
    R -- pin_lookup / electrical_spec --> S1[Scoped hybrid search<br/>datasheets]
    R -- doc_search or low confidence --> S2[Hybrid search<br/>all documents]
    R -- at_command --> A[AT finder<br/>exact + semantic]
    S1 & S2 & A --> C[Compose<br/>LLM optional, else extractive]
    C --> V{Verify<br/>numbers grounded<br/>in cited pages?}
    V -- no --> E[Fall back to quoting sources]
    V -- yes --> H{State-changing<br/>AT command?}
    E --> H
    H -- yes --> HITL[Human approval<br/>LangGraph interrupt]
    H -- no --> OUT[Answer + page citations]
    HITL --> OUT
```

| Component | Where |
|---|---|
| PDF parsing (header/footer removal), section-aware chunking | `src/dsagent/ingest/` |
| Hybrid retrieval: bge-small embeddings + BM25 + RRF, chip-aware filtering, scopes | `src/dsagent/retrieval/hybrid.py` |
| AT-command index and finder (exact token match, then semantic match) | `src/dsagent/tools/at_commands.py` |
| Router: synthetic data, four-way comparison, fine-tuning | `src/dsagent/router/` |
| LangGraph agent with checkpointed human approval | `src/dsagent/agent/graph.py` |
| Guardrails: injection filter, numeric grounding check | `src/dsagent/agent/guardrails.py` |
| REST API (`/ask`, `/approve`, `/route`) | `src/dsagent/api/main.py` |
| MCP server (`ask`, `search_docs`, `find_at_command`, `route_query`) | `src/dsagent/mcp_server.py` |
| Evals | `evals/` → `reports/` |

**LLM is optional.** Set `OPENAI_API_KEY`, and optionally `OPENAI_BASE_URL` for OpenRouter or a local server, to have answers written by an LLM. The model must cite numbered passages. Any number in its answer that does not appear in a cited passage makes the agent reject the answer and quote the sources instead. Without a key, the agent answers extractively, so it runs fully offline and in CI.

---

## Quick start

```bash
make setup     # Python 3.12 venv (uv) + dependencies
make build     # download PDFs, parse, chunk, index (about 20 s on an M4)
make train     # generate router data, compare 4 approaches, save the fine-tuned router
make eval      # end-to-end retrieval evaluation
make test      # 19 tests (unit, API, integration)
make serve     # REST API on http://localhost:8000/docs
make mcp       # MCP server over stdio
```

Example:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"query": "What supply voltage should I use for the ESP32?"}'
# -> route electrical_spec (0.98), answer quoting "2.3 V to 3.6 V", citation: ESP32 datasheet p.19

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"query": "How do I join a Wi-Fi network using AT commands?"}'
# -> status needs_approval (AT+CWJAP changes saved settings); POST /approve to continue
```

MCP client configuration:

```json
{ "mcpServers": { "datasheet-agent": { "command": "/path/to/datasheet-agent/.venv/bin/python",
                                        "args": ["-m", "dsagent.mcp_server"] } } }
```

Once the models are cached, set `HF_HUB_OFFLINE=1` to skip Hugging Face network checks.

---

## Status and limitations

- Evaluation sets are small (150 routing questions, 30 retrieval questions) and were written by the author. Treat the numbers as directional, and add your own questions in `evals/`.
- Three documents, two chip families. Adding a document means one entry in `data/sources.yaml` plus a chip alias in `retrieval/hybrid.py`.
- The `Dockerfile` has not been built on the development machine yet (the Docker daemon was off). The in-memory index will move to Postgres/pgvector for shared deployment.
- Not yet measured: LLM answer quality (faithfulness and correctness), which needs an API key and a judged answer set.

**Roadmap:** router v2 trained on natural AT phrasing and scored on a new dev set · reranker fine-tuned on datasheet text · pgvector backend · LLM faithfulness evals in CI · Next.js UI · publish the router on the Hugging Face Hub.

---

## Data and licensing

Vendor PDFs are downloaded from their public URLs (`data/sources.yaml`) for local indexing and are **not** redistributed. Code: MIT.

Built by Mohd Sadab Khan with AI-assisted development (Claude Code). Every metric is produced by the scripts in this repository.
