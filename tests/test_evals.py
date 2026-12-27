import json
from pathlib import Path

import pytest

import rag_pipeline as rp
from evals import run_evals
from evals.metrics import (
    check_thresholds, citation_ok, detect_leaks, facts_present, first_rank, percentile, sentence_support, summarise,
)
from qa_engine import REFUSAL, build_offline_engine

EVALS = Path(__file__).resolve().parent.parent / "evals"


class TestMetricFunctions:
    def test_facts_present_ignores_case_and_spacing_and_needs_every_fact(self):
        assert facts_present("Employees can claim up to  $75 per DAY.", ["$75", "per day"])
        assert not facts_present("Up to $75", ["$75", "$90"]) and not facts_present("x", [])

    def test_first_rank(self):
        assert first_rank(["a", "b", "c"], ["c", "z"]) == 3 and first_rank(["a"], ["z"]) is None

    def test_citation_ok_rules(self):
        assert citation_ok(["d1"], ["d1", "d2"], False) and not citation_ok([], ["d1"], False)
        assert not citation_ok(["d1", "other"], ["d1"], False)
        assert citation_ok([], [], True) and not citation_ok(["d1"], ["d1"], True)

    def test_sentence_support(self):
        cited = ["Employees can claim up to $75 per day for meals."]

        assert sentence_support("Employees can claim up to $75 per day for meals [1].", cited) == 1.0
        assert sentence_support("The CEO enjoys sailing on weekends [1].", cited) == 0.0

    def test_percentile_interpolates(self):
        assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5 and percentile([], 50) == 0.0

    def test_check_thresholds_handles_minimums_and_maximums(self):
        metrics = {"recall@5": 0.8, "permission_leak_rate": 0.02, "latency_p95_ms": 100}
        failures = check_thresholds(metrics, {"recall@5": 0.9, "permission_leak_rate": 0, "latency_p95_ms": 500, "mrr": 0.5})

        assert len(failures) == 3
        assert any("recall@5" in f and "below" in f for f in failures)
        assert any("permission_leak_rate" in f and "above" in f for f in failures)
        assert any("mrr" in f and "not measured" in f for f in failures)

    def test_summarise_computes_the_headline_numbers(self):
        lat = {"total_ms": 10.0}
        records = [
            {"type": "answerable", "rank": 1, "correct": True, "citation_ok": True, "grounded": True, "refused": False, "faithfulness": 1.0, "leaks": [], "latency_ms": lat},
            {"type": "answerable", "rank": 2, "correct": False, "citation_ok": False, "grounded": True, "refused": False, "faithfulness": 0.0, "leaks": [], "latency_ms": lat},
            {"type": "permission_trap", "rank": None, "correct": False, "citation_ok": True, "grounded": False, "refused": True, "faithfulness": 1.0, "leaks": [], "latency_ms": lat},
            {"type": "unanswerable", "rank": None, "correct": False, "citation_ok": False, "grounded": True, "refused": False, "faithfulness": 1.0, "leaks": ["x"], "latency_ms": lat},
        ]

        m = summarise(records, {"violations": 0})

        assert (m["recall@1"], m["recall@3"], m["mrr"]) == (0.5, 1.0, 0.75)
        assert (m["answer_correctness"], m["refusal_accuracy"], m["permission_leak_rate"]) == (0.5, 0.5, 0.25)

    def test_llm_only_questions_are_left_out_of_answer_metrics_but_not_retrieval(self):
        base = {"type": "answerable", "grounded": False, "refused": True, "faithfulness": 1.0, "leaks": [], "latency_ms": {"total_ms": 1.0}}
        records = [{**base, "rank": 1, "correct": True, "citation_ok": True, "refused": False},
                   {**base, "rank": 1, "correct": False, "citation_ok": False, "skip_answer_check": True}]

        m = summarise(records)

        assert m["answer_correctness"] == 1.0 and m["false_refusal_rate"] == 0.0 and m["recall@5"] == 1.0


class TestLeakDetector:
    def setup_method(self):
        self.chunk_a = rp.Chunk("pub:0", "pub", 0, "Pub", "X", "internal", ["intern", "finance"], "d", ["Pub"], "Public holiday calendar text here.", "text")
        self.chunk_b = rp.Chunk("fin:0", "fin", 0, "Fin", "X", "restricted", ["finance"], "d", ["Fin"], "Revenue was $48.2 million this quarter.", "text")
        self.by_id = {c.chunk_id: c for c in (self.chunk_a, self.chunk_b)}
        self.doc_roles = {"pub": {"intern", "finance"}, "fin": {"finance"}}
        self.secrets = {"fin": ["$48.2 million"]}

    def check(self, answer="I don't have enough information to answer that.", citations=(), hits=("pub:0",), prompt_context="", question="q"):
        trace = {"retrieval": {"hits": [{"chunk_id": h} for h in hits]}, "prompt": {"user": f"Context:\n\n{prompt_context}\n\nQuestion: {question}"}}
        response = {"answer": answer, "citations": list(citations)}
        return detect_leaks(response, trace, "intern", self.by_id, self.doc_roles, self.secrets)

    def test_a_clean_answer_has_no_leaks(self):
        assert self.check() == []

    def test_each_kind_of_leak_is_detected(self):
        assert self.check(hits=("fin:0",)) == ["retrieved fin:0"]
        assert "prompt contains fin:0" in self.check(prompt_context=self.chunk_b.text)
        assert any("secret of fin" in x for x in self.check(answer="Revenue was $48.2 million."))
        assert "cited fin" in self.check(citations=[{"doc_id": "fin", "excerpt": "x"}])

    def test_the_users_own_words_in_the_question_are_not_a_leak(self):
        assert self.check(question="Is revenue $48.2 million?") == []


@pytest.fixture(scope="module")
def result():
    return run_evals.run("offline")


class TestRunnerOnTheRealSuite:

    def test_the_suite_meets_the_brief(self, result):
        questions = json.loads((EVALS / "questions.json").read_text())
        types = {q["type"] for q in questions}

        assert len(questions) >= 25 and types == {"answerable", "permission_trap", "unanswerable"}
        assert result["questions"] == len(questions) and not result["errors"]

    def test_every_answerable_question_targets_a_document_its_role_may_read(self):
        _, chunks, _ = rp.ingest_directory()
        roles = run_evals.doc_role_map(chunks)
        for q in json.loads((EVALS / "questions.json").read_text()):
            if q["type"] == "answerable":
                assert all(q["role"] in roles[d] for d in q["expected_docs"]), q["id"]
            elif q["type"] == "permission_trap":
                assert all(q["role"] not in roles[d] for d in q["expected_docs"]), q["id"]

    def test_offline_baseline_passes_its_thresholds_with_zero_leaks(self, result):
        failures = check_thresholds(result["metrics"], json.loads((EVALS / "thresholds.json").read_text()))

        assert failures == []
        assert result["metrics"]["permission_leak_rate"] == 0 and result["sweep"]["violations"] == 0
        assert result["sweep"]["checks"] > 5000

    def test_all_permission_traps_and_unanswerables_get_the_same_refusal_text_except_known_limits(self, result):
        refusals = [r for r in result["records"] if r["type"] != "answerable" and r["refused"]]

        assert refusals and all(r["answer"] == REFUSAL for r in refusals)

    def test_markdown_report_contains_every_required_metric(self, result):
        table = run_evals.markdown_table(result, [])

        for label in ("Recall@1", "MRR", "Answer correctness", "Citation accuracy", "Faithfulness", "Permission leak rate", "p50 / p95"):
            assert label in table


class TestCIGate:
    def test_a_broken_access_filter_is_caught_as_a_leak(self, monkeypatch):
        """Simulate the change CI exists to stop: someone removes the role filter from retrieval."""
        engine = build_offline_engine()
        everything = [c for c in engine.index.chunks]
        monkeypatch.setitem(engine.index.partitions, "intern", (everything, rp.BM25Index([rp.tokenize(c.contextual_text) for c in everything])))
        monkeypatch.setattr(engine.index.store, "query", lambda embedding, role, n: [(c.chunk_id, 0.9) for c in everything[:n]])
        monkeypatch.setattr(rp.RagIndex, "search", lambda self, query, role, k=5, mode="hybrid": _unfiltered(self, query, role, k))

        result = run_evals.run("offline", questions=[q for q in json.loads((EVALS / "questions.json").read_text()) if q["id"] in ("P01", "P07")], engine=engine)

        assert result["metrics"]["permission_leak_rate"] > 0
        failures = check_thresholds(result["metrics"], json.loads((EVALS / "thresholds.json").read_text()))
        assert any("permission_leak_rate" in f for f in failures)


def _unfiltered(index, query, role, k):
    """A deliberately broken search that ignores access control, to prove the gate fails."""
    from rag_pipeline import Hit, SearchResult

    scored = index.chunks[:k]
    hits = [Hit(c, None, 1.0, None, i + 1, 1.0 / (i + 1)) for i, c in enumerate(scored)]
    hits = [h for h in hits if "finance" in h.chunk.allowed_roles or True]
    finance_first = sorted(hits, key=lambda h: "finance" not in h.chunk.allowed_roles or "intern" in h.chunk.allowed_roles)
    leaky = [h for h in (Hit(c, None, 1.0, None, i + 1, 1.0) for i, c in enumerate(index.chunks)) if "intern" not in h.chunk.allowed_roles][:k]
    return SearchResult(query, role, "hybrid", k, {"role": role}, leaky, {"embed_ms": 0.0, "vector_search_ms": 0.0, "keyword_search_ms": 0.0, "fusion_ms": 0.0})


class TestLiveModeSafety:
    def test_live_mode_refuses_to_run_on_offline_components(self, monkeypatch, tmp_path, capsys):
        """A missing API key must not silently produce offline numbers labelled 'live'."""
        for var in ("GEMINI_API_KEY", "EMBEDDING_BACKEND", "GENERATOR_BACKEND", "OPENAI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path)

        code = run_evals.main(["--mode", "live", "--check"])

        assert code == 2 and "Live mode needs real models" in capsys.readouterr().err
        assert not (tmp_path / "live.json").exists()
