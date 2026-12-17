PY := .venv/bin/python
export TOKENIZERS_PARALLELISM := false

.PHONY: setup build data train eval test serve mcp all

setup:            ## create the venv and install dependencies
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements.txt && uv pip install --python $(PY) -e .

build:            ## download PDFs -> parse -> chunk -> AT index -> embeddings
	$(PY) -m dsagent.ingest.build

data:             ## generate synthetic router training data
	$(PY) -m dsagent.router.data_gen

train: data       ## train + compare router approaches, save the fine-tuned router
	$(PY) -m dsagent.router.train

eval:             ## end-to-end retrieval evaluation (writes reports/retrieval_metrics.json)
	$(PY) evals/run_evals.py

test:
	$(PY) -m pytest -q

serve:            ## REST API on :8000
	$(PY) -m uvicorn dsagent.api.main:app --port 8000

mcp:              ## MCP server over stdio
	$(PY) -m dsagent.mcp_server

all: setup build train eval test
