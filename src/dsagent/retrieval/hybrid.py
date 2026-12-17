"""Hybrid retrieval: dense embeddings + BM25, fused with reciprocal rank fusion (RRF),
with optional scoping by document kind and section, and an optional cross-encoder reranker."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from dsagent.config import EMBED_MODEL, PROCESSED_DIR, QUERY_INSTRUCTION, RERANK_MODEL

_TOKEN = re.compile(r"[a-z0-9]+(?:[+._/-][a-z0-9]+)*")

# Route-specific scopes: which document kinds to search and which section words to favour.
SCOPES: dict[str, dict] = {
    "pin_lookup": {"kinds": {"datasheet"},
                   "boost": re.compile(r"pin|gpio|pad|io mux|iomux|pinout|alternate function|ball", re.I)},
    "electrical_spec": {"kinds": {"datasheet"},
                        "boost": re.compile(r"electrical|characteristic|operating condition|absolute maximum|"
                                            r"voltage|current|consumption|temperature|power", re.I)},
    "at_command": {"kinds": {"at_manual"}, "boost": None},
    "doc_search": {"kinds": {"datasheet", "at_manual"}, "boost": None},
}


# Which documents belong to which chip family. A question that names a chip is only
# searched in that chip's documents (when that leaves anything to search).
CHIP_DOCS: list[tuple[re.Pattern, set[str]]] = [
    (re.compile(r"\besp[-\s]?32\b|\besp-?at\b", re.I), {"esp32_datasheet", "esp_at_guide"}),
    (re.compile(r"\bstm32\w*|\bf40[57]\w*", re.I), {"stm32f407_datasheet"}),
]


def detect_docs(query: str) -> set[str]:
    found: set[str] = set()
    for pattern, docs in CHIP_DOCS:
        if pattern.search(query):
            found |= docs
    return found


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    page: int
    section: str
    text: str
    score: float


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


def embed_passages(texts: list[str]) -> np.ndarray:
    vecs = _embedder().encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    vec = _embedder().encode([QUERY_INSTRUCTION + text], normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vec[0], dtype=np.float32)


class HybridIndex:
    """In-memory hybrid index over chunks.jsonl + embeddings.npy.

    The same chunk records and vectors can be loaded into Postgres/pgvector for a shared
    deployment (see docker-compose.yml); the in-memory index keeps local runs and CI simple.
    """

    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        assert len(chunks) == len(embeddings), "chunks and embeddings out of sync"
        self.chunks = chunks
        self.emb = embeddings
        self.bm25 = BM25Okapi([tokenize(c["section"] + " " + c["text"]) for c in chunks])
        self.kinds = np.array([c["kind"] for c in chunks])
        self.doc_ids = np.array([c["doc_id"] for c in chunks])

    @classmethod
    def load(cls, directory: Path = PROCESSED_DIR) -> "HybridIndex":
        chunks = [json.loads(ln) for ln in (directory / "chunks.jsonl").read_text().splitlines() if ln]
        emb = np.load(directory / "embeddings.npy")
        return cls(chunks, emb)

    def search(self, query: str, k: int = 5, scope: str | None = None,
               rerank: bool = False, candidates: int = 50, mode: str = "hybrid") -> list[Hit]:
        """mode: "hybrid" (dense + BM25 fused), "dense" or "bm25" (single-signal baselines)."""
        spec = SCOPES.get(scope or "doc_search", SCOPES["doc_search"])
        allowed = np.isin(self.kinds, list(spec["kinds"]))
        named = detect_docs(query)
        if named:
            narrowed = allowed & np.isin(self.doc_ids, list(named))
            if narrowed.any():
                allowed = narrowed

        dense = self.emb @ embed_query(query)
        dense = np.where(allowed, dense, -np.inf)
        lexical = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        lexical = np.where(allowed, lexical, -np.inf)

        dense_rank = np.argsort(-dense)[:candidates] if mode in ("hybrid", "dense") else []
        lex_rank = np.argsort(-lexical)[:candidates] if mode in ("hybrid", "bm25") else []
        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_rank):
            if np.isfinite(dense[idx]):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(lex_rank):
            if np.isfinite(lexical[idx]) and lexical[idx] > 0:
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank)

        boost = spec.get("boost")
        if boost is not None:
            for idx in fused:
                c = self.chunks[idx]
                if boost.search(c["section"]) or boost.search(c["text"][:300]):
                    fused[idx] *= 1.15

        order = sorted(fused, key=fused.get, reverse=True)[: max(k, candidates if rerank else k)]
        if rerank and order:
            pairs = [(query, self.chunks[i]["text"]) for i in order]
            scores = _reranker().predict(pairs, show_progress_bar=False)
            order = [i for _, i in sorted(zip(scores, order), key=lambda t: -t[0])]
            final_scores = {i: float(s) for s, i in zip(sorted(scores, reverse=True), order)}
        else:
            final_scores = {i: fused[i] for i in order}

        hits = []
        for i in order[:k]:
            c = self.chunks[i]
            hits.append(Hit(c["id"], c["doc_id"], c["page"], c["section"], c["text"], final_scores[i]))
        return hits
