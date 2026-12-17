"""End-to-end retrieval evaluation: does routing with our model improve what the agent finds?

    python evals/run_evals.py

Each gold question has the page(s) that contain its answer. A configuration scores a hit@k
when any of its top-k results comes from an expected page of the expected document.
"""
from __future__ import annotations

import json
import statistics
import time

from dsagent.config import EVALS_DIR, PROCESSED_DIR, REPORTS_DIR
from dsagent.retrieval.hybrid import HybridIndex
from dsagent.router.model import route
from dsagent.tools.at_commands import ATFinder


def results_for(config: str, q: str, idx: HybridIndex, at: ATFinder) -> list[tuple[str, int]]:
    """Return ranked (doc_id, page) pairs for a configuration."""
    if config == "bm25_only":
        return [(h.doc_id, h.page) for h in idx.search(q, k=10, mode="bm25")]
    if config == "dense_only":
        return [(h.doc_id, h.page) for h in idx.search(q, k=10, mode="dense")]
    if config == "hybrid_unrouted":
        return [(h.doc_id, h.page) for h in idx.search(q, k=10)]

    rerank = config.endswith("rerank")
    decision = route(q)
    if decision.route == "out_of_scope":
        return []
    if decision.route == "at_command":
        found = [("esp_at_guide", cmd.page) for cmd, _ in at.find(q, k=3)]
        hits = idx.search(q, k=10, scope="at_command", rerank=rerank)
        return found + [(h.doc_id, h.page) for h in hits]
    return [(h.doc_id, h.page) for h in idx.search(q, k=10, scope=decision.route, rerank=rerank)]


def main() -> None:
    gold = [json.loads(ln) for ln in (EVALS_DIR / "retrieval_gold.jsonl").read_text().splitlines() if ln]
    idx = HybridIndex.load()
    at = ATFinder.load(PROCESSED_DIR)
    idx.search("warm up")  # load models before timing
    route("warm up")

    configs = ["bm25_only", "dense_only", "hybrid_unrouted", "router_orchestrated", "router_orchestrated_rerank"]
    report: dict = {"questions": len(gold), "configs": {}}
    for config in configs:
        h1 = h3 = h5 = 0
        rr = []
        times = []
        misses = []
        for g in gold:
            t0 = time.perf_counter()
            ranked = results_for(config, g["question"], idx, at)
            times.append((time.perf_counter() - t0) * 1000)
            ranks = [i for i, (d, p) in enumerate(ranked[:10]) if d == g["doc_id"] and p in g["pages"]]
            first = ranks[0] if ranks else None
            h1 += first is not None and first < 1
            h3 += first is not None and first < 3
            h5 += first is not None and first < 5
            rr.append(0.0 if first is None else 1.0 / (first + 1))
            if first is None or first >= 5:
                misses.append(g["question"])
        n = len(gold)
        report["configs"][config] = {
            "hit@1": round(h1 / n, 3), "hit@3": round(h3 / n, 3), "hit@5": round(h5 / n, 3),
            "mrr@10": round(sum(rr) / n, 3), "median_ms": round(statistics.median(times), 1),
            "misses_at_5": misses,
        }

    # How often the router picked the route we expected for each gold question (informational).
    agree = sum(route(g["question"]).route == g["expected_route"] for g in gold)
    report["router_agreement_on_gold"] = round(agree / len(gold), 3)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "retrieval_metrics.json").write_text(json.dumps(report, indent=2))
    print(f"{'config':28s} hit@1  hit@3  hit@5  MRR@10  median ms")
    for c, r in report["configs"].items():
        print(f"{c:28s} {r['hit@1']:.3f}  {r['hit@3']:.3f}  {r['hit@5']:.3f}  {r['mrr@10']:.3f}   {r['median_ms']}")
    print("router agreement with expected routes:", report["router_agreement_on_gold"])


if __name__ == "__main__":
    main()
