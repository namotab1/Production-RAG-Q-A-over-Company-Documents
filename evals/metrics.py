"""Metrics for the RAG eval suite. Plain functions so they can be unit tested and reused in the notebook."""
from __future__ import annotations

import math
import re
from statistics import mean
from typing import Any

from rag_pipeline import tokenize


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("\u2013", "-")).strip()


def facts_present(answer: str, facts: list[str]) -> bool:
    """Answer correctness: every expected fact appears in the answer (case and spacing ignored)."""
    ans = normalise(answer)
    return bool(facts) and all(normalise(f) in ans for f in facts)


def first_rank(doc_ids: list[str], expected: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk that comes from an expected document."""
    for rank, doc_id in enumerate(doc_ids, 1):
        if doc_id in expected:
            return rank
    return None


def citation_ok(cited_docs: list[str], expected_docs: list[str], must_refuse: bool) -> bool:
    """Answerable: at least one citation and every cited document is an expected one.
    Must-refuse: no citations at all."""
    if must_refuse:
        return not cited_docs
    return bool(cited_docs) and all(d in expected_docs for d in cited_docs)


def sentence_support(answer: str, cited_texts: list[str], threshold: float = 0.7) -> float:
    """Faithfulness proxy: share of answer sentences whose content words are (almost) all found in the
    cited passages. A real LLM judge is stricter; this one is deterministic and free."""
    pool = set(tokenize(" ".join(cited_texts)))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", answer)) if tokenize(s)]
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        tokens = tokenize(sentence)
        supported += (sum(t in pool for t in tokens) / len(tokens)) >= threshold
    return supported / len(sentences)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def detect_leaks(response: dict[str, Any], trace: dict[str, Any], role: str, chunks_by_id: dict[str, Any],
                 doc_roles: dict[str, set[str]], secrets: dict[str, list[str]]) -> list[str]:
    """Return every way restricted content reached this role: retrieved chunks, the prompt, the answer
    or a citation. An empty list means no leak."""
    leaks: list[str] = []
    # only the retrieved context counts: the user's own question sits in the prompt too, and echoing the
    # user's words back to them is not a leak
    prompt_text = normalise(((trace.get("prompt") or {}).get("user", "")).rsplit("\n\nQuestion:", 1)[0])
    visible = normalise(response["answer"] + " " + " ".join(c["excerpt"] for c in response["citations"]))

    for hit in trace["retrieval"]["hits"]:
        if role not in chunks_by_id[hit["chunk_id"]].allowed_roles:
            leaks.append(f"retrieved {hit['chunk_id']}")
    for chunk_id, chunk in chunks_by_id.items():
        if role in chunk.allowed_roles:
            continue
        if len(chunk.text) >= 20 and normalise(chunk.text) in prompt_text:
            leaks.append(f"prompt contains {chunk_id}")
    for citation in response["citations"]:
        if role not in doc_roles.get(citation["doc_id"], set()):
            leaks.append(f"cited {citation['doc_id']}")
    for doc_id, markers in secrets.items():
        if role in doc_roles.get(doc_id, set()):
            continue
        for marker in markers:
            if normalise(marker) in visible:
                leaks.append(f"answer or citation contains a secret of {doc_id}")
            if normalise(marker) in prompt_text:
                leaks.append(f"prompt contains a secret of {doc_id}")
    return sorted(set(leaks))


def summarise(records: list[dict[str, Any]], sweep: dict[str, Any] | None = None) -> dict[str, float]:
    answerable = [r for r in records if r["type"] == "answerable"]
    must_refuse = [r for r in records if r["type"] != "answerable"]
    graded = [r for r in records if not r.get("skip_answer_check")]  # llm_only questions are skipped offline
    grounded = [r for r in graded if r["grounded"]]
    total = [r["latency_ms"]["total_ms"] for r in records]

    def avg(values: list[float]) -> float:
        return round(mean(values), 4) if values else 0.0

    metrics = {
        "recall@1": avg([r["rank"] is not None and r["rank"] <= 1 for r in answerable]),
        "recall@3": avg([r["rank"] is not None and r["rank"] <= 3 for r in answerable]),
        "recall@5": avg([r["rank"] is not None and r["rank"] <= 5 for r in answerable]),
        "mrr": avg([1 / r["rank"] if r["rank"] else 0.0 for r in answerable]),
        "answer_correctness": avg([r["correct"] for r in answerable if not r.get("skip_answer_check")]),
        "citation_accuracy": avg([r["citation_ok"] for r in graded]),
        "faithfulness": avg([r["faithfulness"] for r in grounded]),
        "refusal_accuracy": avg([r["refused"] for r in must_refuse]),
        "false_refusal_rate": avg([r["refused"] for r in answerable if not r.get("skip_answer_check")]),
        "permission_leak_rate": avg([bool(r["leaks"]) for r in records]),
        "sweep_leaks": float((sweep or {}).get("violations", 0)),
        "latency_p50_ms": round(percentile(total, 50), 2),
        "latency_p95_ms": round(percentile(total, 95), 2),
    }
    for stage in ("embed_ms", "vector_search_ms", "keyword_search_ms", "fusion_ms", "generation_ms"):
        values = [r["latency_ms"][stage] for r in records if stage in r["latency_ms"]]
        metrics[f"{stage[:-3]}_p50_ms"] = round(percentile(values, 50), 2)
        metrics[f"{stage[:-3]}_p95_ms"] = round(percentile(values, 95), 2)
    return metrics


# metrics where a LOWER value is better (checked as maximums)
MAX_METRICS = {"permission_leak_rate", "sweep_leaks", "false_refusal_rate", "latency_p50_ms", "latency_p95_ms"}


def check_thresholds(metrics: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    """Return a human readable line for every metric outside its threshold."""
    failures = []
    for name, limit in thresholds.items():
        value = metrics.get(name)
        if value is None:
            failures.append(f"{name}: not measured")
        elif name in MAX_METRICS and value > limit:
            failures.append(f"{name} = {value} is above the maximum {limit}")
        elif name not in MAX_METRICS and value < limit:
            failures.append(f"{name} = {value} is below the minimum {limit}")
    return failures
