"""Ingestion pipeline CLI: download -> parse -> chunk -> AT index -> embeddings.

    python -m dsagent.ingest.build            # build everything (downloads missing PDFs)
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from dsagent.config import PROCESSED_DIR, RAW_DIR, SOURCES_FILE
from dsagent.ingest.chunk import chunk_pages
from dsagent.ingest.parse import parse_pdf
from dsagent.retrieval.hybrid import embed_passages
from dsagent.tools.at_commands import ATFinder, build_at_index, save_at_index


def load_sources() -> list[dict]:
    return yaml.safe_load(SOURCES_FILE.read_text())["sources"]


def pdf_path(source_id: str) -> Path:
    return RAW_DIR / source_id / f"{source_id}.pdf"


def download(source: dict) -> Path:
    path = pdf_path(source["id"])
    if path.exists() and path.read_bytes()[:4] == b"%PDF":
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(source["url"], headers={"User-Agent": "Mozilla/5.0 (dsagent ingest)"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    if data[:4] != b"%PDF":
        raise RuntimeError(f"{source['id']}: URL did not return a PDF")
    path.write_bytes(data)
    return path


def main() -> None:
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    stats = []
    for src in load_sources():
        path = download(src)
        pages = parse_pdf(path, src["id"])
        chunks = chunk_pages(pages, kind=src["kind"])
        all_chunks.extend(chunks)
        stats.append({"id": src["id"], "pages": len(pages), "chunks": len(chunks)})
        if src["kind"] == "at_manual":
            index = build_at_index(pages)
            save_at_index(index, PROCESSED_DIR / "at_commands.json")
            at_vecs = embed_passages([ATFinder.passage(c) for c in index.values()])
            np.save(PROCESSED_DIR / "at_embeddings.npy", at_vecs)
            stats[-1]["at_commands"] = len(index)
        print(f"parsed {src['id']}: {stats[-1]}")

    with (PROCESSED_DIR / "chunks.jsonl").open("w") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c.to_dict()) + "\n")
    t1 = time.time()
    emb = embed_passages([f"{c.section}\n{c.text}" for c in all_chunks])
    np.save(PROCESSED_DIR / "embeddings.npy", emb)
    summary = {"sources": stats, "total_chunks": len(all_chunks), "embedding_dim": int(emb.shape[1]),
               "parse_seconds": round(t1 - t0, 1), "embed_seconds": round(time.time() - t1, 1)}
    (PROCESSED_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
