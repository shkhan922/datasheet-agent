# Handoff

## Pick up on another computer

1. `git clone https://github.com/shkhan922/datasheet-agent && cd datasheet-agent`
2. `make setup`: needs [uv](https://docs.astral.sh/uv/); creates `.venv` on Python 3.12. On Windows without `make`, run the commands under each target in the `Makefile` by hand (use `.venv\Scripts\python`).
3. `make build` downloads the three vendor PDFs and builds the index; `make train` regenerates the router data and fine-tunes the router; `make eval` rewrites `reports/`; `make test` runs the tests.

Nothing private to copy by hand. `data/raw/`, `data/processed/` and `models/` are git-ignored and rebuilt by step 3. An LLM key is optional (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `DSAGENT_LLM_MODEL`): set it in your shell, never in the repo.

## Where things stand (17 Dec 2026)

- v0.1 published: PDF pipeline, hybrid retrieval (bge-small + BM25), fine-tuned MiniLM router (88.7% on 150 hand-written questions; rules 70%), LangGraph agent with guardrails and a human approval step, FastAPI and MCP server. Routing lifts retrieval MRR from 0.48 to 0.60.
- 19 tests. CI installs the light set (`requirements-ci.txt`, no torch); the integration tests skip there because there are no built models.
- The `Dockerfile` has never been built.

## Owner's next actions

- Build the Docker image once (`docker build -t dsagent .`) and update the README's limitations line.
- Decide whether to publish the router on the Hugging Face Hub.

## Next agent session's first tasks

1. Router v2: add natural-language AT phrasings ("join my wifi over serial") to training, score on a new dev set, keep `evals/router_eval.jsonl` untouched as the test set.
2. LLM faithfulness eval on a small judged answer set (needs a key from the owner).
3. pgvector backend behind the same `HybridIndex.search` interface.
