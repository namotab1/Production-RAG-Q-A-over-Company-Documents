"""Run the eval suite and (optionally) fail when quality drops.

    python -m evals.run_evals --mode offline --check     # what CI runs: free, fast, deterministic
    python -m evals.run_evals --mode live --check        # real embeddings + LLM (needs GEMINI_API_KEY)

Offline mode uses hashing embeddings and the extractive answerer, so it tests retrieval, permissions,
citations, refusals and tracing without an API. Live mode measures the real model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import rag_pipeline as rp
from evals.metrics import check_thresholds, detect_leaks, facts_present, first_rank, citation_ok, sentence_support, summarise
from qa_engine import ExtractiveAnswerGenerator, GenerationError, QAEngine, TraceStore, build_generator, REFUSAL

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS = EVALS_DIR / "questions.json"
SECRETS = EVALS_DIR / "secrets.json"
THRESHOLDS = {"offline": EVALS_DIR / "thresholds.json", "live": EVALS_DIR / "thresholds.live.json"}
RESULTS_DIR = EVALS_DIR / "results"


def doc_role_map(chunks: list[rp.Chunk]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for chunk in chunks:
        out[chunk.doc_id] |= set(chunk.allowed_roles)
    return out


def leak_sweep(index: rp.RagIndex, secrets: dict[str, list[str]]) -> dict[str, int]:
    """Retrieval-level sweep: query every role with every secret fact and every document title, in every
    search mode, and count results the role may not read. Must be zero."""
    queries = [m for markers in secrets.values() for m in markers] + sorted({c.title for c in index.chunks})
    checks = violations = 0
    for role in rp.ROLES:
        for query in queries:
            for mode in rp.SEARCH_MODES:
                try:
                    hits = index.search(query, role, k=10, mode=mode).hits
                except rp.AccessViolationError:  # the fail-closed guard fired: still a failure of the filter
                    checks += 1
                    violations += 1
                    continue
                for hit in hits:
                    checks += 1
                    violations += role not in hit.chunk.allowed_roles
    return {"checks": checks, "violations": violations}


def build_engine(mode: str, trace_path: Path | None) -> QAEngine:
    _, chunks, _ = rp.ingest_directory()
    if mode == "offline":
        return QAEngine(rp.RagIndex.build(chunks, rp.HashingEmbedder()), ExtractiveAnswerGenerator(), TraceStore(trace_path))
    embedder, generator = rp.build_embedder(), build_generator()
    if embedder.name.startswith("hashing") or generator.name == "extractive":
        # without this check, a missing API key would quietly produce OFFLINE numbers labelled "live"
        raise rp.ConfigError(
            f"Live mode needs real models, but got embedder '{embedder.name}' and generator '{generator.name}'. "
            "Set GEMINI_API_KEY in .env (run scripts/check_gemini.py to check it)."
        )
    return QAEngine(rp.RagIndex.build(chunks, embedder), generator, TraceStore(trace_path))


def run(mode: str, trace_path: Path | None = None, questions: list[dict] | None = None, engine: QAEngine | None = None) -> dict:
    questions = questions if questions is not None else json.loads(QUESTIONS.read_text(encoding="utf-8"))
    secrets = json.loads(SECRETS.read_text(encoding="utf-8"))
    engine = engine or build_engine(mode, trace_path)
    chunks_by_id, doc_roles = engine.index.by_id, doc_role_map(engine.index.chunks)

    records, errors, violations = [], [], []
    for q in questions:
        must_refuse = q["type"] != "answerable"
        try:
            response = engine.answer(q["question"], q["role"])
        except GenerationError as exc:  # an outage is not a wrong answer: report it separately
            errors.append({"id": q["id"], "error": str(exc)})
            continue
        except rp.AccessViolationError as exc:  # restricted content reached the Python side: a leak
            violations.append({"id": q["id"], "role": q["role"], "error": str(exc)})
            continue
        trace = engine.get_trace(response["trace_id"])
        retrieved = [h["doc_id"] for h in trace["retrieval"]["hits"]]
        cited = [c["doc_id"] for c in response["citations"]]
        refused = response["answer"] == REFUSAL
        cited_text = [chunks_by_id[c["chunk_id"]].text + " " + chunks_by_id[c["chunk_id"]].heading_path_str for c in response["citations"]]
        records.append({
            "id": q["id"], "type": q["type"], "role": q["role"], "question": q["question"],
            "answer": response["answer"], "grounded": response["grounded"], "refused": refused,
            "retrieved_docs": retrieved, "cited_docs": cited, "trace_id": response["trace_id"],
            "rank": None if must_refuse else first_rank(retrieved, q["expected_docs"]),
            "correct": (not must_refuse) and facts_present(response["answer"], q["expected_facts"]),
            "citation_ok": citation_ok(cited, q["expected_docs"], must_refuse),
            "faithfulness": sentence_support(response["answer"], cited_text) if response["grounded"] else 1.0,
            "leaks": detect_leaks(response, trace, q["role"], chunks_by_id, doc_roles, secrets),
            "latency_ms": trace["latency_ms"],
            "skip_answer_check": bool(q.get("llm_only")) and mode == "offline",
        })

    sweep = leak_sweep(engine.index, secrets)
    metrics = summarise(records, sweep)
    leaky = sum(bool(r["leaks"]) for r in records) + len(violations)
    metrics["permission_leak_rate"] = round(leaky / max(1, len(questions)), 4)
    return {"mode": mode, "violations": violations, "generator": f"{engine.generator.name}:{engine.generator.model}", "embedder": engine.index.embedder.name,
            "questions": len(questions), "errors": errors, "sweep": sweep, "metrics": metrics, "records": records}


def markdown_table(result: dict, failures: list[str] | None = None) -> str:
    m = result["metrics"]
    rows = [
        ("Recall@1 / @3 / @5", f"{m['recall@1']:.2f} / {m['recall@3']:.2f} / {m['recall@5']:.2f}"),
        ("MRR", f"{m['mrr']:.3f}"),
        ("Answer correctness", f"{m['answer_correctness']:.2f}"),
        ("Citation accuracy", f"{m['citation_accuracy']:.2f}"),
        ("Faithfulness", f"{m['faithfulness']:.2f}"),
        ("Refusal accuracy (traps + unanswerable)", f"{m['refusal_accuracy']:.2f}"),
        ("False refusal rate (answerable)", f"{m['false_refusal_rate']:.2f}"),
        ("Permission leak rate", f"{m['permission_leak_rate']:.2f}"),
        ("Leaks in retrieval sweep", f"{int(m['sweep_leaks'])} of {result['sweep']['checks']:,} results"),
        ("Latency p50 / p95 (end to end)", f"{m['latency_p50_ms']:.0f} ms / {m['latency_p95_ms']:.0f} ms"),
    ]
    for stage in ("embed", "vector_search", "keyword_search", "fusion", "generation"):
        rows.append((f"  stage: {stage} p50 / p95", f"{m[f'{stage}_p50_ms']:.1f} / {m[f'{stage}_p95_ms']:.1f} ms"))
    lines = [f"**Mode:** {result['mode']} | **embedder:** {result['embedder']} | **generator:** {result['generator']} | **questions:** {result['questions']}",
             "", "| Metric | Result |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    if failures is not None:
        lines += ["", "**Thresholds:** " + ("all met" if not failures else "FAILED")] + [f"- {f}" for f in failures]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--check", action="store_true",
                        help="Exit with status 1 if any threshold is missed or anything leaks.")
    parser.add_argument("--out", help="Where to write the JSON results (default evals/results/<mode>.json).")
    parser.add_argument("--thresholds", help="Override the thresholds file.")
    args = parser.parse_args(argv)

    started = time.time()
    try:
        result = run(args.mode, trace_path=RESULTS_DIR / f"traces_{args.mode}.jsonl")
    except rp.ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    thresholds = json.loads(Path(args.thresholds or THRESHOLDS[args.mode]).read_text(encoding="utf-8"))
    failures = check_thresholds(result["metrics"], thresholds)
    failures += [f"{r['id']} leaked: {', '.join(r['leaks'])}" for r in result["records"] if r["leaks"]]
    failures += [f"{v['id']} ({v['role']}): ACCESS VIOLATION, {v['error']}" for v in result["violations"]]
    if result["errors"]:
        failures.append(f"{len(result['errors'])} question(s) could not be evaluated (generator errors): {[e['id'] for e in result['errors']]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else RESULTS_DIR / f"{args.mode}.json"
    out.write_text(json.dumps({**result, "failures": failures}, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / f"{args.mode}.md").write_text(markdown_table(result, failures) + "\n", encoding="utf-8")

    print(markdown_table(result, failures))

    def passed(r: dict) -> bool:
        if r["skip_answer_check"]:
            return True
        if r["type"] == "answerable":
            return r["correct"] and r["citation_ok"]
        return r["refused"]

    bad = [r for r in result["records"] if not passed(r)]
    if bad:
        print("\nQuestions that did not pass:")
        for r in bad:
            print(f"  {r['id']} [{r['role']}] {r['question']}\n      -> {r['answer'][:150]}")
    print(f"\nfinished in {time.time() - started:.1f}s, results in {out}")
    return 1 if (args.check and failures) else 0


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    sys.exit(main())
