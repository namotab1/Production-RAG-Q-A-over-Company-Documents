import json
import math
from pathlib import Path

import pytest

try:  # openai >= 3 uses httpx2; older SDK versions use httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

import rag_pipeline as rp
from llm_client import RateLimiter, call_with_retries, is_retryable
from rag_pipeline import (
    BM25Index, CachingEmbedder, Chunk, ConfigError, HashingEmbedder, IndexMismatchError, OpenAICompatibleEmbedder,
    RagIndex, UnknownRoleError, AccessViolationError, reciprocal_rank_fusion, tokenize,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_chunk(doc_id, text, roles, index=0, path=("Doc",)):
    return Chunk(chunk_id=f"{doc_id}:{index}", doc_id=doc_id, index=index, title="Doc", department="X",
                 sensitivity="internal", allowed_roles=sorted(roles), last_updated="2026-01-01",
                 heading_path=list(path), text=text, kind="text")


@pytest.fixture(scope="module")
def dataset_index():
    _, chunks, _ = rp.ingest_directory()
    return RagIndex.build(chunks, HashingEmbedder())


class TestTokenizerAndBM25:
    def test_tokenize_lowercases_drops_stopwords_and_stems(self):
        assert tokenize("What are the Meal Policies for Employees?") == ["meal", "policy", "employee"]
        assert tokenize("Q3 revenue was $48.2 million") == ["q3", "revenue", "48.2", "million"]
        assert tokenize("the company's matches") == ["company", "match"]  # no stray 's', matches -> match

    def test_rare_terms_outscore_common_terms(self):
        docs = [tokenize(t) for t in ["policy meals travel", "policy leave days", "policy security password", "policy remote work"]]
        scores = BM25Index(docs).scores(tokenize("password policy"))

        assert max(scores, key=scores.get) == 2

    def test_only_matching_documents_get_a_score(self):
        bm25 = BM25Index([["alpha", "beta"], ["gamma"]])

        assert set(bm25.scores(["alpha"])) == {0} and bm25.scores(["zzz"]) == {}

    def test_term_frequency_saturates_and_short_documents_are_favoured(self):
        s = BM25Index([["a"] * 3 + ["pad"] * 30, ["a"], ["a", "a", "a"]]).scores(["a"])

        assert s[1] > s[0] and s[2] > s[1] and s[2] < 3 * s[1]

    def test_empty_corpus_is_safe(self):
        assert BM25Index([]).scores(["x"]) == {}


class TestFusion:
    def test_ids_ranked_well_by_both_lists_win(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60)

        assert sorted(fused, key=fused.get, reverse=True)[:2] == ["a", "c"]
        assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)

    def test_a_list_can_be_empty(self):
        assert reciprocal_rank_fusion([[], ["a"]]) == {"a": pytest.approx(1 / 61)}


class TestEmbedders:
    def test_hashing_embedder_is_deterministic_normalised_and_lexically_sensible(self):
        e = HashingEmbedder()
        a1, a2 = e.embed_query("meal limit when travelling"), e.embed_query("meal limit when travelling")
        meals, password = e.embed_query("daily meals allowance"), e.embed_query("password length rules")
        cosine = lambda u, v: sum(x * y for x, y in zip(u, v))

        assert a1 == a2 and math.isclose(sum(x * x for x in a1), 1.0, rel_tol=1e-9)
        assert cosine(a1, meals) > cosine(a1, password)

    def test_openai_compatible_embedder_batches_orders_and_sends_float_format(self):
        from openai import OpenAI

        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append(body)
            data = [{"object": "embedding", "index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(body["input"])][::-1]
            return httpx.Response(200, json={"object": "list", "data": data, "model": body["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1}})

        client = OpenAI(api_key="k", base_url="https://mock.test/v1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        vectors = OpenAICompatibleEmbedder("gemini-embedding-001", client=client, batch_size=2).embed_documents(["a", "bb", "ccc"])

        assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
        assert [len(c["input"]) for c in calls] == [2, 1]
        assert all(c["model"] == "gemini-embedding-001" and c["encoding_format"] == "float" for c in calls)

    def test_openai_compatible_embedder_rejects_a_short_response(self):
        from openai import OpenAI

        handler = lambda r: httpx.Response(200, json={"object": "list", "data": [], "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        client = OpenAI(api_key="k", base_url="https://mock.test/v1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

        with pytest.raises(RuntimeError, match="0 vectors for 2 texts"):
            OpenAICompatibleEmbedder("m", client=client).embed_documents(["a", "b"])

    def test_caching_embedder_never_embeds_the_same_text_twice(self, tmp_path):
        class Counting(HashingEmbedder):
            def __init__(self):
                super().__init__(64)
                self.calls = []

            def embed_documents(self, texts):
                self.calls.append(list(texts))
                return super().embed_documents(texts)

        inner = Counting()
        cached = CachingEmbedder(inner, tmp_path / "c.sqlite")
        first = cached.embed_documents(["alpha beta", "gamma", "alpha beta"])
        second = cached.embed_documents(["gamma", "delta"])

        assert inner.calls == [["alpha beta", "gamma"], ["delta"]]
        assert first[0] == first[2] and second[0] == first[1]
        again = CachingEmbedder(Counting(), tmp_path / "c.sqlite")
        again.embed_documents(["alpha beta"])
        assert again.hits == 1 and again.misses == 0

    def test_build_embedder_selection_and_errors(self, monkeypatch, tmp_path):
        for var in ("EMBEDDING_BACKEND", "GEMINI_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        assert rp.build_embedder().name == "hashing-512"
        with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
            rp.build_embedder("gemini")
        with pytest.raises(ConfigError, match="Unknown"):
            rp.build_embedder("word2vec")
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        embedder = rp.build_embedder(cache_path=tmp_path / "c.sqlite")
        assert embedder.name == "gemini:gemini-embedding-001" and isinstance(embedder, CachingEmbedder)


class TestRetries:
    class Flaky(Exception):
        def __init__(self, status):
            self.status_code = status

    def test_temporary_failures_are_retried_with_backoff(self):
        attempts, sleeps = [], []

        def fn():
            attempts.append(1)
            if len(attempts) < 3:
                raise self.Flaky(429)
            return "ok"

        assert call_with_retries(fn, sleep=sleeps.append, base_delay_s=1.0) == "ok"
        assert len(attempts) == 3 and len(sleeps) == 2

    def test_permanent_failures_are_not_retried(self):
        attempts = []

        def fn():
            attempts.append(1)
            raise self.Flaky(401)

        with pytest.raises(self.Flaky):
            call_with_retries(fn, sleep=lambda s: None)
        assert len(attempts) == 1 and not is_retryable(self.Flaky(400)) and is_retryable(self.Flaky(503))

    def test_gives_up_after_the_attempt_limit(self):
        with pytest.raises(self.Flaky):
            call_with_retries(lambda: (_ for _ in ()).throw(self.Flaky(429)), attempts=3, sleep=lambda s: None)

    def test_rate_limiter_enforces_a_minimum_gap(self):
        now, slept = [0.0], []
        limiter = RateLimiter(2.0, clock=lambda: now[0], sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
        limiter.wait()
        now[0] += 0.5
        limiter.wait()

        assert slept == [pytest.approx(1.5)]


class TestRoleBasedRetrieval:
    def small_index(self):
        chunks = [
            make_chunk("public_doc", "The office opens at nine every morning.", set(rp.ROLES), 0),
            make_chunk("finance_doc", "Quarterly revenue was forty eight million dollars.", {"finance", "exec"}, 0),
            make_chunk("nobody_doc", "Undeclared draft says revenue might change.", set(), 0),
        ]
        return RagIndex.build(chunks, HashingEmbedder())

    def test_a_role_only_ever_sees_chunks_it_may_read(self):
        index = self.small_index()
        intern = index.search("quarterly revenue million dollars", "intern")
        finance = index.search("quarterly revenue million dollars", "finance")

        assert {h.chunk.doc_id for h in intern.hits} == {"public_doc"}
        assert "finance_doc" in {h.chunk.doc_id for h in finance.hits}
        assert all("nobody_doc" != h.chunk.doc_id for h in finance.hits)

    def test_filters_applied_are_reported(self):
        result = self.small_index().search("revenue", "finance")

        assert result.filters["vector_where"] == {"role_finance": True} and result.filters["keyword_index"] == "bm25[finance]"
        assert result.filters["readable_chunks"] == 2

    def test_unknown_role_is_rejected_not_defaulted(self):
        for role in ("ceo", ""):
            with pytest.raises(UnknownRoleError):
                self.small_index().search("revenue", role)

    def test_bm25_statistics_of_a_role_ignore_documents_it_cannot_read(self):
        public = [make_chunk(f"p{i}", f"public note number {i} about parking", set(rp.ROLES)) for i in range(5)]
        restricted = [make_chunk(f"r{i}", "parking parking parking secret parking", {"exec"}) for i in range(20)]
        without = RagIndex.build(public, HashingEmbedder())
        with_restricted = RagIndex.build(public + restricted, HashingEmbedder())

        a = without.search("parking", "intern", mode="keyword")
        b = with_restricted.search("parking", "intern", mode="keyword")

        assert [h.keyword_score for h in a.hits] == [h.keyword_score for h in b.hits]
        assert with_restricted.partitions["exec"][1].n == 25 and with_restricted.partitions["intern"][1].n == 5

    def test_defence_in_depth_catches_a_misbehaving_vector_store(self):
        index = self.small_index()
        index.store.query = lambda embedding, role, n: [("finance_doc:0", 0.99)]

        with pytest.raises(AccessViolationError):
            index.search("revenue", "intern", mode="semantic")

    def test_modes_return_scores_from_the_right_rankers(self):
        index = self.small_index()
        sem = index.search("office opens", "intern", mode="semantic").hits[0]
        key = index.search("office opens", "intern", mode="keyword").hits[0]
        both = index.search("office opens", "intern", mode="hybrid").hits[0]

        assert sem.keyword_score is None and sem.semantic_score is not None
        assert key.semantic_score is None and key.keyword_score is not None
        assert both.semantic_score is not None and both.keyword_score is not None

    def test_keyword_mode_returns_nothing_for_unseen_words(self):
        assert self.small_index().search("zebra giraffe", "intern", mode="keyword").hits == []

    def test_timings_are_recorded_per_stage(self):
        assert set(self.small_index().search("office", "intern").timings_ms) == {"embed_ms", "vector_search_ms", "keyword_search_ms", "fusion_ms"}

    def test_index_persists_and_reopens_and_detects_a_different_embedder(self, tmp_path):
        _, chunks, _ = rp.ingest_directory()
        built = RagIndex.build(chunks, HashingEmbedder(), tmp_path / "idx")
        reopened = RagIndex.open(tmp_path / "idx", HashingEmbedder())

        assert [h.chunk.chunk_id for h in built.search("meal limit", "employee").hits] == \
               [h.chunk.chunk_id for h in reopened.search("meal limit", "employee").hits]
        with pytest.raises(IndexMismatchError, match="rebuild"):
            RagIndex.open(tmp_path / "idx", HashingEmbedder(dim=128))
        with pytest.raises(FileNotFoundError):
            RagIndex.open(tmp_path / "missing", HashingEmbedder())


class TestOnTheRealDataset:
    def test_finds_the_meal_limit(self, dataset_index):
        top = dataset_index.search("What is the daily meal limit when travelling?", "employee").hits[0]

        assert top.chunk.doc_id == "hr_travel_policy" and "$75" in top.chunk.text

    def test_finds_a_value_inside_a_table(self, dataset_index):
        hits = dataset_index.search("hotel nightly cap for a tier 2 city", "employee").hits

        assert any(h.chunk.kind == "table" and "$240" in h.chunk.text for h in hits)

    def test_same_question_different_roles(self, dataset_index):
        finance = dataset_index.search("What was Q3 FY26 revenue?", "finance").hits
        intern = dataset_index.search("What was Q3 FY26 revenue?", "intern").hits

        assert finance[0].chunk.doc_id == "fin_q3_revenue_report"
        assert "fin_q3_revenue_report" not in {h.chunk.doc_id for h in intern}

    def test_leak_sweep_no_role_ever_retrieves_a_chunk_it_may_not_read(self, dataset_index):
        secrets = json.loads((PROJECT_ROOT / "evals" / "secrets.json").read_text())
        queries = [s for markers in secrets.values() for s in markers] + [c.title for c in dataset_index.chunks[::7]]
        checked = 0
        for role in rp.ROLES:
            for query in queries:
                for mode in rp.SEARCH_MODES:
                    for hit in dataset_index.search(query, role, k=10, mode=mode).hits:
                        assert role in hit.chunk.allowed_roles, f"{role} got {hit.chunk.chunk_id} for {query!r} ({mode})"
                        checked += 1
        assert checked > 500

    def test_undeclared_documents_are_unreachable_for_every_role(self, dataset_index):
        for role in rp.ROLES:
            for query in ("admin panel port 8443 staging jump host", "Enterprise list price $4,900 per month"):
                docs = {h.chunk.doc_id for h in dataset_index.search(query, role, k=10).hits}
                assert not docs & {"eng_unreviewed_pentest_notes", "untagged_draft_notes"}
