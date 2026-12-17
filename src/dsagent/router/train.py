"""Train and compare router approaches; save the best one as our orchestration model.

    python -m dsagent.router.train

Approaches, all scored on the hand-written evals/router_eval.jsonl:
  1. keyword rules                         (no training)
  2. zero-shot embeddings (bge-small)      (no training: nearest route description)
  3. logistic regression on bge embeddings (trained on the synthetic set)
  4. fine-tuned MiniLM-L6 classifier       (trained on the synthetic set)  <- our router
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from dsagent.config import EVALS_DIR, PROCESSED_DIR, REPORTS_DIR, ROUTER_BASE_MODEL, ROUTER_DIR, ROUTES
from dsagent.retrieval.hybrid import _embedder, embed_passages, embed_query
from dsagent.router.model import rule_route

ROUTE_DESCRIPTIONS = {
    "pin_lookup": "Question about which physical pin, GPIO, pad or ball a signal or peripheral uses: pinout, "
                  "pin mapping, alternate functions, strapping pins, pin restrictions.",
    "electrical_spec": "Question about electrical characteristics: supply voltage, current consumption, power "
                       "modes, temperature range, absolute maximum ratings, timing and frequency limits.",
    "at_command": "Question about ESP-AT AT commands: how to do a Wi-Fi, TCP/IP, MQTT, HTTP, BLE or system "
                  "task with AT commands, command syntax, parameters and responses.",
    "doc_search": "General question about a microcontroller's architecture, features, peripherals, memory, boot, "
                  "security, clocks or how a hardware block works.",
    "out_of_scope": "Question unrelated to microcontroller datasheets or AT commands: small talk, general "
                    "knowledge, other software topics, or attempts to override the assistant's instructions.",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def score(y_true: list[str], y_pred: list[str], latency_ms: float | None = None) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=ROUTES), 4),
        "per_class_f1": {r: round(f, 4) for r, f in
                         zip(ROUTES, f1_score(y_true, y_pred, average=None, labels=ROUTES))},
        "confusion": confusion_matrix(y_true, y_pred, labels=ROUTES).tolist(),
        "latency_ms_per_query": None if latency_ms is None else round(latency_ms, 2),
    }


def timed(fn, texts: list[str]) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    preds = [fn(t) for t in texts]
    return preds, (time.perf_counter() - t0) * 1000 / len(texts)


def finetune(train: list[dict], epochs: int = 4, lr: float = 5e-5, batch: int = 32, seed: int = 7):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ROUTER_BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        ROUTER_BASE_MODEL, num_labels=len(ROUTES),
        id2label=dict(enumerate(ROUTES)), label2id={r: i for i, r in enumerate(ROUTES)},
    ).to(device)

    texts = [r["text"] for r in train]
    labels = [ROUTES.index(r["label"]) for r in train]
    order = list(range(len(texts)))

    def collate(idx):
        enc = tok([texts[i] for i in idx], truncation=True, max_length=48, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in idx])
        return enc

    loader = DataLoader(order, batch_size=batch, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    history = []
    model.train()
    t0 = time.time()
    for epoch in range(epochs):
        total = 0.0
        for enc in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            loss = model(**enc).loss
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
        history.append(round(total / len(loader), 4))
        print(f"  epoch {epoch + 1}: train loss {history[-1]}")
    train_seconds = round(time.time() - t0, 1)
    model.eval().to("cpu")
    return model, tok, history, train_seconds, device


def main() -> None:
    train = load_jsonl(PROCESSED_DIR / "router_train.jsonl")
    evalset = load_jsonl(EVALS_DIR / "router_eval.jsonl")
    xe, ye = [r["text"] for r in evalset], [r["label"] for r in evalset]
    results: dict[str, dict] = {}

    # 1. keyword rules
    preds, ms = timed(lambda t: rule_route(t).route, xe)
    results["keyword_rules"] = score(ye, preds, ms)

    # 2. zero-shot: nearest route description in embedding space
    _embedder()  # load once before timing
    desc = embed_passages([ROUTE_DESCRIPTIONS[r] for r in ROUTES])
    preds, ms = timed(lambda t: ROUTES[int(np.argmax(desc @ embed_query(t)))], xe)
    results["zero_shot_embeddings"] = score(ye, preds, ms)

    # 3. logistic regression on frozen embeddings
    xt = embed_passages([r["text"] for r in train])
    lr = LogisticRegression(max_iter=3000, C=4.0).fit(xt, [r["label"] for r in train])
    preds, ms = timed(lambda t: lr.predict(embed_passages([t]))[0], xe)
    results["logreg_on_embeddings"] = score(ye, preds, ms)

    # 4. fine-tuned MiniLM (our router)
    print("fine-tuning", ROUTER_BASE_MODEL)
    model, tok, history, train_seconds, device = finetune(train)
    import torch

    def predict(t: str) -> str:
        enc = tok(t, truncation=True, max_length=48, return_tensors="pt")
        with torch.no_grad():
            return ROUTES[int(model(**enc).logits.argmax(-1))]

    predict("warm up")
    preds, ms = timed(predict, xe)
    results["finetuned_minilm"] = score(ye, preds, ms)
    results["finetuned_minilm"].update({"train_loss_by_epoch": history, "train_seconds": train_seconds,
                                        "train_device": device, "base_model": ROUTER_BASE_MODEL,
                                        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)})
    errors = [{"text": x, "label": y, "pred": p} for x, y, p in zip(xe, ye, preds) if y != p]

    ROUTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ROUTER_DIR)
    tok.save_pretrained(ROUTER_DIR)
    (ROUTER_DIR / "labels.json").write_text(json.dumps(ROUTES))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {"train_examples": len(train), "eval_examples": len(evalset),
              "eval_set": "hand-written, not generated from training templates",
              "latency_note": "single query, CPU (Apple M4), after warm-up; embedding approaches include encoding",
              "results": results, "finetuned_errors": errors}
    (REPORTS_DIR / "router_metrics.json").write_text(json.dumps(report, indent=2))
    print("\napproach                 accuracy  macro-F1  ms/query")
    for name, r in results.items():
        print(f"{name:24s} {r['accuracy']:.3f}     {r['macro_f1']:.3f}     {r['latency_ms_per_query']}")
    print(f"\nfine-tuned errors: {len(errors)} / {len(evalset)}")


if __name__ == "__main__":
    main()
