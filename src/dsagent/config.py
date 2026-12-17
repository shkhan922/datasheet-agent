"""Central configuration: paths, model names and pipeline constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("DSAGENT_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EVALS_DIR = ROOT / "evals"
SOURCES_FILE = DATA_DIR / "sources.yaml"

# Retrieval embeddings (dense side of hybrid search).
EMBED_MODEL = os.environ.get("DSAGENT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = os.environ.get("DSAGENT_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# The router: our own fine-tuned classifier that orchestrates the agent.
ROUTER_BASE_MODEL = os.environ.get("DSAGENT_ROUTER_BASE", "sentence-transformers/all-MiniLM-L6-v2")
ROUTER_DIR = MODELS_DIR / "router"
ROUTES = ["pin_lookup", "electrical_spec", "at_command", "doc_search", "out_of_scope"]

# Below this router confidence the agent falls back to broad hybrid search.
ROUTER_MIN_CONFIDENCE = float(os.environ.get("DSAGENT_ROUTER_MIN_CONF", "0.55"))

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150

# Optional LLM for answer synthesis (any OpenAI-compatible endpoint). Without a key the
# agent answers extractively with page citations, so it runs fully offline.
LLM_MODEL = os.environ.get("DSAGENT_LLM_MODEL", "gpt-4o-mini")
LLM_BASE_URL = os.environ.get("OPENAI_BASE_URL")  # e.g. OpenRouter or a local server
LLM_API_KEY = os.environ.get("OPENAI_API_KEY")
