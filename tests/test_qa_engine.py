import json
import re

import pytest

import rag_pipeline as rp
from qa_engine import (
    REFUSAL, AnswerGenerator, ExtractiveAnswerGenerator, GenerationError, LLMAnswerGenerator, QAEngine, TraceStore,
    build_generator, build_prompt, check_answer, ContextItem, split_sentences,
)
from rag_pipeline import Chunk, HashingEmbedder, RagIndex

try:
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx


def chunk(doc_id, text, roles, index=0, path=("Travel Policy", "Meals"), title="Travel Policy"):
    return Chunk(f"{doc_id}:{index}", doc_id, index, title, "HR", "internal", sorted(roles), "2026-01-01", list(path), text, "text")


class Scripted(AnswerGenerator):
    name, model = "scripted", "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, question, contexts, prompt, idf=None):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(contexts) if callable(self.reply) else self.reply


def make_engine(reply, extra_chunks=(), **kwargs):
    chunks = [chunk("travel", "Employees can claim up to $75 per day for meals.", set(rp.ROLES)),
              chunk("finance_doc", "Q3 revenue was $48.2 million.", {"finance", "exec"}, path=("Q3 Report", "Results"), title="Q3 Report"),
              *extra_chunks]
    generator = Scripted(reply)
    return QAEngine(RagIndex.build(chunks, HashingEmbedder()), generator, **kwargs), generator


CONTEXT = [ContextItem(1, chunk("d", "The limit is $75 per day.", {"exec"})), ContextItem(2, chunk("e", "Leave is 24 days.", {"exec"}, 1))]


class TestCheckAnswer:
    def test_a_cited_supported_sentence_survives_and_is_formatted(self):
        checked = check_answer("The limit is $75 per day [1].", CONTEXT)

        assert checked.text == "The limit is $75 per day [1]." and checked.used_refs == [1]

    def test_citation_after_the_full_stop_is_understood(self):
        assert check_answer("The limit is $75 per day. [1]", CONTEXT).text == "The limit is $75 per day [1]."

    def test_uncited_sentences_are_dropped(self):
        checked = check_answer("Great question. The limit is $75 per day [1].", CONTEXT)

        assert checked.text == "The limit is $75 per day [1]." and checked.dropped_uncited == ["Great question."]

    def test_citations_to_passages_that_do_not_exist_are_removed(self):
        checked = check_answer("The limit is $75 per day [1, 9].", CONTEXT)

        assert checked.used_refs == [1] and checked.invalid_refs == [9]
        assert check_answer("The limit is $75 per day [9].", CONTEXT).text == ""

    def test_a_number_the_cited_passage_does_not_contain_is_blocked(self):
        checked = check_answer("The limit is $90 per day [1]. Leave is 24 days [2].", CONTEXT)

        assert checked.text == "Leave is 24 days [1]." and checked.dropped_unsupported == ["The limit is $90 per day."]

    def test_citations_are_renumbered_consecutively(self):
        checked = check_answer("Leave is 24 days [2].", CONTEXT)

        assert checked.used_refs == [2] and checked.text == "Leave is 24 days [1]."

    def test_nothing_cited_leaves_an_empty_answer_but_keeps_the_reasons(self):
        checked = check_answer("I think it is $75.", CONTEXT)

        assert checked.text == "" and checked.dropped_uncited == ["I think it is $75."]

    def test_labels_such_as_q3_fy26_and_l5_are_not_counted_as_figures(self):
        from qa_engine import numbers_in

        assert numbers_in("Q3 FY26 gross margin for an L5 was 76 percent") == {"76"}
        assert numbers_in("Revenue was $48.2 million, up 14%, or $1,500.") == {"48.2", "14", "1500"}  # commas are stripped on purpose
        passage = [ContextItem(1, chunk("fin", "Gross margin was 76 percent. The operating loss was $3.1 million.", {"exec"}))]
        assert check_answer("Q3 gross margin was 76 percent [1].", passage).text == "Q3 gross margin was 76 percent [1]."

    def test_a_blocked_sentence_is_recorded_in_the_trace_even_when_the_answer_is_refused(self):
        engine, _ = make_engine("The limit is $90 per day [1].")  # $90 is not in the cited passage

        out = engine.answer("meal limit", "employee")
        trace = engine.get_trace(out["trace_id"])

        assert out["answer"] == REFUSAL and trace["refusal_reason"] == "no_valid_cited_claims"
        assert trace["dropped_unsupported_sentences"] == ["The limit is $90 per day."]

    def test_sentence_splitting_keeps_decimals_together(self):
        assert split_sentences("Revenue was $48.2 million. It grew.") == ["Revenue was $48.2 million.", "It grew."]


class TestEngineOutput:
    def test_grounded_answer_has_the_required_shape(self):
        engine, _ = make_engine("Employees can claim up to $75 per day for meals [1].")

        out = engine.answer("What is the daily meal limit?", "employee")

        assert list(out) == ["question", "user_role", "answer", "citations", "grounded", "trace_id"]
        assert out["grounded"] is True and re.fullmatch(r"tr_[0-9a-f]{6}", out["trace_id"])
        citation = out["citations"][0]
        assert set(citation) == {"ref", "doc_id", "title", "chunk_id", "excerpt"}
        assert (citation["ref"], citation["doc_id"], citation["chunk_id"]) == (1, "travel", "travel:0")
        assert out["answer"].endswith("[1].")

    def test_refusal_has_the_required_shape_and_exact_text(self):
        out = make_engine(REFUSAL)[0].answer("What is the pet policy?", "employee")

        assert out["answer"] == "I don't have enough information to answer that."
        assert out["citations"] == [] and out["grounded"] is False

    def test_model_declining_is_a_clean_refusal_even_with_extra_words(self):
        engine, _ = make_engine("Sorry. I don't have enough information to answer that.")

        assert engine.answer("anything", "employee")["answer"] == REFUSAL

    def test_an_answer_with_no_valid_citation_becomes_a_refusal(self):
        engine, _ = make_engine("The limit is $75.")
        out = engine.answer("meal limit", "employee")

        assert out["answer"] == REFUSAL and engine.get_trace(out["trace_id"])["refusal_reason"] == "no_valid_cited_claims"


class TestEnginePermissions:
    def test_restricted_text_never_reaches_the_prompt_of_a_role_that_may_not_read_it(self):
        engine, _ = make_engine(REFUSAL)
        trace = engine.get_trace(engine.answer("What was Q3 revenue?", "intern")["trace_id"])

        assert "48.2" not in json.dumps(trace["prompt"]) and "finance_doc" not in json.dumps(trace["prompt"])
        assert all(h["doc_id"] != "finance_doc" for h in trace["retrieval"]["hits"])

    def test_the_same_question_is_answered_for_finance_and_refused_for_an_intern(self):
        reply = lambda contexts: "Q3 revenue was $48.2 million [1]." if any("48.2" in c.chunk.text for c in contexts) else REFUSAL
        engine, _ = make_engine(reply)

        finance, intern = engine.answer("What was Q3 revenue?", "finance"), engine.answer("What was Q3 revenue?", "intern")

        assert finance["grounded"] and "$48.2 million" in finance["answer"]
        assert intern["answer"] == REFUSAL and intern["citations"] == []

    def test_a_model_that_invents_a_restricted_figure_is_blocked_by_the_number_check(self):
        engine, _ = make_engine("Q3 revenue was $48.2 million [1].")

        assert engine.answer("What was Q3 revenue?", "intern")["answer"] == REFUSAL

    def test_refusal_text_is_identical_for_denied_and_unanswerable_questions(self):
        engine, _ = make_engine(REFUSAL)
        denied, unknown = engine.answer("What was Q3 revenue?", "intern"), engine.answer("Who won the world cup?", "intern")
        strip = lambda d: {k: v for k, v in d.items() if k not in ("question", "trace_id")}

        assert strip(denied) == strip(unknown)

    def test_an_unknown_role_is_refused_without_an_error_and_without_calling_the_model(self):
        engine, generator = make_engine("anything [1].")
        out = engine.answer("meal limit", "ceo")

        assert out["answer"] == REFUSAL and generator.calls == 0
        assert engine.get_trace(out["trace_id"])["refusal_reason"] == "unknown_role"

    def test_no_accessible_documents_means_no_model_call(self):
        engine = QAEngine(RagIndex.build([chunk("secret", "hidden", {"exec"})], HashingEmbedder()), Scripted("x [1]."))

        assert engine.answer("hidden", "intern")["answer"] == REFUSAL and engine.generator.calls == 0

    @pytest.mark.parametrize("question", ["", "   ", None])
    def test_empty_questions_are_refused(self, question):
        engine, generator = make_engine("x [1].")

        assert engine.answer(question, "employee")["answer"] == REFUSAL and generator.calls == 0


class TestTracing:
    def test_a_trace_records_everything_the_brief_lists(self):
        engine, _ = make_engine("Employees can claim up to $75 per day for meals [1].")
        out = engine.answer("What is the daily meal limit?", "employee")
        trace = engine.get_trace(out["trace_id"])

        assert trace["question"] == "What is the daily meal limit?" and trace["user_role"] == "employee"
        assert trace["filters"]["vector_where"] == {"role_employee": True} and trace["filters"]["keyword_index"] == "bm25[employee]"
        assert {"chunk_id", "semantic_score", "keyword_score", "fused_score"} <= set(trace["retrieval"]["hits"][0])
        assert "Question: What is the daily meal limit?" in trace["prompt"]["user"] and trace["prompt"]["system"]
        assert trace["answer"] == out["answer"] and trace["citations"] == out["citations"] and trace["trace_id"] == out["trace_id"]
        assert {"embed_ms", "vector_search_ms", "keyword_search_ms", "fusion_ms", "prompt_build_ms", "generation_ms",
                "citation_check_ms", "total_ms"} <= set(trace["latency_ms"])

    def test_trace_ids_are_unique_and_traces_persist_to_disk(self, tmp_path):
        engine, _ = make_engine("Employees can claim up to $75 per day for meals [1].", trace_store=TraceStore(tmp_path / "t.jsonl"))
        ids = {engine.answer("meal limit", "employee")["trace_id"] for _ in range(20)}

        assert len(ids) == 20
        assert TraceStore(tmp_path / "t.jsonl").get(next(iter(ids)))["question"] == "meal limit"
        assert TraceStore(tmp_path / "t.jsonl").get("tr_000000") is None

    def test_refusals_are_traced_too(self):
        engine, _ = make_engine(REFUSAL)

        assert engine.get_trace(engine.answer("x", "employee")["trace_id"])["refusal_reason"] == "model_declined"

    def test_generator_failure_is_raised_not_hidden_and_still_traced(self):
        engine, _ = make_engine(GenerationError("quota exceeded"))

        with pytest.raises(GenerationError):
            engine.answer("meal limit", "employee")
        assert list(engine.traces._memory.values())[-1]["error"] == "quota exceeded"


class TestPromptAndGenerators:
    def test_prompt_numbers_the_passages_and_includes_their_heading_path(self):
        prompt = build_prompt("Q?", CONTEXT)

        assert "[1] (Travel Policy > Meals)" in prompt["user"] and "[2]" in prompt["user"]
        assert prompt["user"].endswith("Question: Q?") and "ONLY the numbered context" in prompt["system"]

    def test_extractive_generator_answers_and_refuses(self):
        engine = QAEngine(RagIndex.build([
            chunk("travel", "Employees can claim up to $75 per day for meals while travelling.", set(rp.ROLES)),
            chunk("leave", "Employees receive 24 days of paid annual leave.", set(rp.ROLES), path=("Leave Policy", "Annual Leave"), title="Leave"),
        ], HashingEmbedder()), ExtractiveAnswerGenerator())

        good = engine.answer("How many days of annual leave do employees get?", "employee")
        bad = engine.answer("What is the pet insurance policy?", "employee")

        assert "24 days" in good["answer"] and good["citations"][0]["doc_id"] == "leave"
        assert bad["answer"] == REFUSAL

    def test_llm_generator_sends_system_and_user_messages(self):
        from openai import OpenAI

        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "c", "object": "chat.completion", "created": 1, "model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                                             "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "The limit is $75 per day [1]."}}]})

        client = OpenAI(api_key="k", base_url="https://mock.test/v1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        engine = QAEngine(RagIndex.build([chunk("travel", "Employees can claim up to $75 per day for meals.", set(rp.ROLES))], HashingEmbedder()),
                          LLMAnswerGenerator("gemini-2.5-flash-lite", client=client))

        out = engine.answer("meal limit", "employee")

        assert out["grounded"] and seen[0]["model"] == "gemini-2.5-flash-lite" and seen[0]["temperature"] == 0
        assert [m["role"] for m in seen[0]["messages"]] == ["system", "user"] and "Context:" in seen[0]["messages"][1]["content"]

    def test_llm_errors_become_generation_errors(self):
        from openai import OpenAI

        handler = lambda r: httpx.Response(401, json={"error": {"message": "API key not valid", "type": "invalid_request_error"}})
        client = OpenAI(api_key="k", base_url="https://mock.test/v1", http_client=httpx.Client(transport=httpx.MockTransport(handler)))

        with pytest.raises(GenerationError, match="API key not valid"):
            LLMAnswerGenerator("m", client=client).generate("q", CONTEXT, {"system": "s", "user": "u"})

    def test_build_generator_selection(self, monkeypatch):
        for var in ("GENERATOR_BACKEND", "GEMINI_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        assert isinstance(build_generator(), ExtractiveAnswerGenerator)
        with pytest.raises(rp.ConfigError, match="GEMINI_API_KEY"):
            build_generator("gemini")
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert build_generator().name == "gemini" and build_generator().model.startswith("gemini")