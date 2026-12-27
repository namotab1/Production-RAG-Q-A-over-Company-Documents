import json
from pathlib import Path

import pytest

import fs_tools
import rag_pipeline as rp
from rag_pipeline import (
    Block, Chunk, DocumentRecord, IngestionError, ManifestError, chunk_blocks, chunk_fixed,
    ingest_directory, parse_docx, parse_markdown, parse_plain_text, policy_from_entry, policy_warnings,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def record(doc_id="doc", title="Travel Policy", roles=("employee",), sensitivity="internal"):
    return DocumentRecord(doc_id=doc_id, title=title, department="HR", sensitivity=sensitivity,
                          allowed_roles=frozenset(roles), last_updated="2026-01-01",
                          source_path=f"{doc_id}.md", file_type="md", policy_declared=True)


# ================================================================== access policy
class TestAccessPolicy:
    def test_no_rules_at_all_defaults_to_most_restrictive(self):
        policy = policy_from_entry(None, "x")

        assert policy.sensitivity == "restricted"
        assert policy.allowed_roles == frozenset()
        assert policy.declared is False

    def test_entry_without_rules_is_also_restrictive(self):
        policy = policy_from_entry({"file": "a.md", "title": "A", "department": "HR"}, "x")

        assert (policy.sensitivity, policy.allowed_roles, policy.declared) == ("restricted", frozenset(), False)

    def test_missing_roles_never_means_public_even_if_sensitivity_is_public(self):
        policy = policy_from_entry({"sensitivity": "public"}, "x")

        assert policy.sensitivity == "public" and policy.allowed_roles == frozenset()
        assert policy.declared is False

    def test_roles_without_sensitivity_keep_the_roles_but_default_sensitivity_to_restricted(self):
        policy = policy_from_entry({"allowed_roles": ["finance"]}, "x")

        assert policy.sensitivity == "restricted" and policy.allowed_roles == {"finance"}
        assert policy.declared is False

    def test_complete_rules_are_declared_and_normalised(self):
        policy = policy_from_entry({"sensitivity": " Confidential ", "allowed_roles": ["Finance", " EXEC "]}, "x")

        assert policy == rp.AccessPolicy("confidential", frozenset({"finance", "exec"}), True)

    def test_explicit_empty_role_list_means_nobody(self):
        policy = policy_from_entry({"sensitivity": "restricted", "allowed_roles": []}, "x")

        assert policy.allowed_roles == frozenset() and policy.declared is True

    def test_unknown_role_is_an_error_not_silently_ignored(self):
        with pytest.raises(ManifestError, match="finanse"):
            policy_from_entry({"sensitivity": "internal", "allowed_roles": ["finanse"]}, "x")

    def test_unknown_sensitivity_and_bad_role_type_are_errors(self):
        with pytest.raises(ManifestError, match="sensitivity"):
            policy_from_entry({"sensitivity": "secret", "allowed_roles": []}, "x")
        with pytest.raises(ManifestError, match="list"):
            policy_from_entry({"sensitivity": "internal", "allowed_roles": "finance"}, "x")

    def test_review_warnings_for_suspicious_combinations(self):
        assert policy_warnings("a", rp.AccessPolicy("restricted", frozenset({"intern"}), True))
        assert policy_warnings("b", rp.AccessPolicy("public", frozenset({"exec"}), True))
        assert not policy_warnings("c", rp.AccessPolicy("restricted", frozenset({"exec"}), True))


# ================================================================== manifest
class TestManifest:
    def test_missing_manifest_means_everything_is_undeclared(self, docs_dir):
        (docs_dir / "a.md").write_text("# A\n\n## S\n\ntext here")

        docs, chunks, report = ingest_directory(docs_dir, docs_dir / "nope.json")

        assert report.undeclared == ["a"]
        assert docs[0].allowed_roles == frozenset() and chunks[0].allowed_roles == []

    def test_invalid_json_and_bad_shape(self, tmp_path):
        bad = tmp_path / "m.json"
        bad.write_text("{not json")
        with pytest.raises(ManifestError, match="valid JSON"):
            rp.load_manifest(bad)
        bad.write_text('{"documents": []}')
        with pytest.raises(ManifestError, match="documents"):
            rp.load_manifest(bad)

    def test_entry_without_file_and_duplicate_files_are_rejected(self, docs_dir, write_manifest):
        (docs_dir / "a.md").write_text("# A\n\ntext")
        with pytest.raises(ManifestError, match="no 'file'"):
            ingest_directory(docs_dir, write_manifest({"a": {"title": "A"}}))
        with pytest.raises(ManifestError, match="twice"):
            ingest_directory(docs_dir, write_manifest({"a": {"file": "a.md"}, "b": {"file": "a.md"}}))

    def test_manifest_entry_whose_file_is_missing_is_reported(self, docs_dir, write_manifest):
        (docs_dir / "a.md").write_text("# A\n\n## S\n\ntext")

        _, _, report = ingest_directory(docs_dir, write_manifest({"a": {"file": "a.md"}, "ghost": {"file": "ghost.md"}}))

        assert report.missing_files == ["ghost.md"]


# ================================================================== parsers
class TestMarkdownParser:
    def test_headings_paragraphs_lists_and_tables(self):
        text = ("# Title\n\n## Meals\n\nEmployees get $75.\nPer day.\n\n- one\n- two\n\n"
                "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\nTail text.")

        title, blocks = parse_markdown(text)

        assert title == "Title"
        assert [(b.kind, b.level) for b in blocks] == [
            ("heading", 2), ("paragraph", 0), ("list", 0), ("table", 0), ("paragraph", 0)]  # the title is not a block
        assert blocks[1].text == "Employees get $75. Per day."
        assert blocks[2].text == "- one\n- two"
        assert blocks[3].rows == [["A", "B"], ["1", "2"], ["3", "4"]]  # separator row dropped

    def test_only_a_leading_level_one_heading_is_the_title(self):
        title, blocks = parse_markdown("Intro text first.\n\n# Later Heading\n\ntext")

        assert title is None
        assert [(b.kind, b.text) for b in blocks][1] == ("heading", "Later Heading")

    def test_a_table_directly_after_a_heading(self):
        _, blocks = parse_markdown("## T\n| a | b |\n|---|---|\n| 1 | 2 |")

        assert [b.kind for b in blocks] == ["heading", "table"]


class TestPlainTextParser:
    TEXT = ("Travel Policy\n\n1. Overview\n\nThis applies to everyone.\n\n2. Meals\n\n"
            "2.1 Limits\n\nThe limit is $75.\n- first item\n- second item\n"
            "City | Cap\nTier 1 | $320\nTier 2 | $240\n\n3. Steps\n\n"
            "1. Submit the form within 30 days.\n2. Attach receipts.\n")

    def test_numbered_headings_levels_lists_and_tables(self):
        title, blocks = parse_plain_text(self.TEXT)

        assert title == "Travel Policy"
        headings = [(b.level, b.text) for b in blocks if b.kind == "heading"]
        assert headings == [(1, "Overview"), (1, "Meals"), (2, "Limits"), (1, "Steps")]
        assert [b.rows for b in blocks if b.kind == "table"] == [[["City", "Cap"], ["Tier 1", "$320"], ["Tier 2", "$240"]]]
        assert [b.text for b in blocks if b.kind == "list"] == ["- first item\n- second item"]

    def test_numbered_sentences_are_not_headings(self):
        _, blocks = parse_plain_text(self.TEXT)

        assert not any(b.kind == "heading" and "Submit the form" in b.text for b in blocks)
        assert any("Submit the form within 30 days." in b.text for b in blocks if b.kind == "paragraph")

    def test_all_caps_lines_are_headings(self):
        _, blocks = parse_plain_text("Policy\n\nOVERVIEW\n\nSome text.")

        assert [(b.kind, b.text) for b in blocks] == [("heading", "Overview"), ("paragraph", "Some text.")]


class TestDocxParser:
    def test_order_is_preserved_unlike_the_flattened_text(self, tmp_path):
        from docx import Document

        doc = Document()
        doc.add_heading("My Policy", 0)
        doc.add_heading("Lodging", 1)
        doc.add_paragraph("Caps per night:")
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Tier", "Cap"
        row = table.add_row().cells
        row[0].text, row[1].text = "1", "$320"
        doc.add_heading("Meals", 1)
        doc.add_paragraph("Meals are $75.")
        doc.add_paragraph("alpha", style="List Bullet")
        doc.add_paragraph("beta", style="List Bullet")
        path = tmp_path / "p.docx"
        doc.save(path)

        title, blocks = parse_docx(path)

        assert title == "My Policy"
        assert [(b.kind, b.text or b.rows) for b in blocks] == [
            ("heading", "Lodging"), ("paragraph", "Caps per night:"),
            ("table", [["Tier", "Cap"], ["1", "$320"]]),
            ("heading", "Meals"), ("paragraph", "Meals are $75."), ("list", "- alpha\n- beta")]


# ================================================================== structure-aware chunking
class TestStructureAwareChunking:
    def test_heading_path_is_attached_to_every_chunk(self):
        blocks = [Block("heading", "Meals", 1), Block("paragraph", "Limit is $75."),
                  Block("heading", "Alcohol", 2), Block("paragraph", "Not reimbursed."),
                  Block("heading", "Lodging", 1), Block("paragraph", "Hotel caps apply.")]

        chunks = chunk_blocks(blocks, record())

        assert [c.heading_path for c in chunks] == [
            ["Travel Policy", "Meals"], ["Travel Policy", "Meals", "Alcohol"], ["Travel Policy", "Lodging"]]
        assert chunks[0].heading_path_str == "Travel Policy > Meals"
        assert chunks[0].contextual_text == "Travel Policy > Meals\nLimit is $75."

    def test_a_leading_heading_that_repeats_the_title_is_not_duplicated(self):
        chunks = chunk_blocks([Block("heading", "Travel Policy", 1), Block("heading", "Meals", 2),
                               Block("paragraph", "x y z")], record())

        assert chunks[0].heading_path == ["Travel Policy", "Meals"]

    def test_chunks_never_cross_a_heading(self):
        blocks = [Block("heading", "A", 1), Block("paragraph", "alpha"), Block("heading", "B", 1), Block("paragraph", "beta")]

        chunks = chunk_blocks(blocks, record())

        assert [c.text for c in chunks] == ["alpha", "beta"]

    def test_short_blocks_in_one_section_are_packed_together(self):
        blocks = [Block("heading", "A", 1), Block("paragraph", "one two"), Block("list", "- x\n- y"), Block("paragraph", "three")]

        chunks = chunk_blocks(blocks, record())

        assert len(chunks) == 1 and "one two" in chunks[0].text and "- x\n- y" in chunks[0].text

    def test_long_section_splits_at_block_boundaries_within_the_word_limit(self):
        blocks = [Block("heading", "A", 1)] + [Block("paragraph", " ".join(["word"] * 40)) for _ in range(6)]

        chunks = chunk_blocks(blocks, record(), max_words=100)

        assert len(chunks) == 3
        assert all(c.word_count <= 100 for c in chunks)
        assert all(c.heading_path == ["Travel Policy", "A"] for c in chunks)

    def test_a_single_huge_paragraph_is_split_on_sentence_boundaries(self):
        sentence = "This is a sentence with exactly ten words in it here."
        blocks = [Block("heading", "A", 1), Block("paragraph", " ".join([sentence] * 30))]

        chunks = chunk_blocks(blocks, record(), max_words=60)

        assert len(chunks) > 1
        assert all(c.word_count <= 60 for c in chunks)
        assert all(c.text.endswith(".") for c in chunks)  # never cut mid-sentence

    def test_a_table_stays_whole_in_its_own_chunk_with_its_lead_in(self):
        rows = [["Tier", "Cap"], ["1", "$320"], ["2", "$240"], ["3", "$170"]]
        blocks = [Block("heading", "Lodging", 1), Block("paragraph", "Intro sentence."),
                  Block("paragraph", "Caps per night:"), Block("table", rows=rows), Block("paragraph", "After the table.")]

        chunks = chunk_blocks(blocks, record())

        assert [c.kind for c in chunks] == ["text", "table", "text"]
        table_chunk = chunks[1]
        assert table_chunk.text.startswith("Caps per night:")
        for cell in ("Tier", "Cap", "$320", "$240", "$170"):
            assert cell in table_chunk.text
        assert "Intro sentence." == chunks[0].text and chunks[2].text == "After the table."

    def test_a_very_long_table_is_split_by_rows_and_repeats_its_header(self):
        rows = [["Name", "Value"]] + [[f"item{i}", "x " * 10] for i in range(40)]

        chunks = chunk_blocks([Block("heading", "T", 1), Block("table", rows=rows)], record(), max_table_words=80)

        tables = [c for c in chunks if c.kind == "table"]
        assert len(tables) > 1
        assert all(c.text.splitlines()[0] == "| Name | Value |" for c in tables)  # header in every part
        assert sum(c.text.count("| item") for c in tables) == 40  # no row lost or duplicated

    def test_ids_are_sequential_and_metadata_is_copied(self):
        chunks = chunk_blocks([Block("heading", "A", 1), Block("paragraph", "x"), Block("heading", "B", 1), Block("paragraph", "y")],
                              record(doc_id="hr_doc", roles=("exec", "finance"), sensitivity="confidential"))

        assert [c.chunk_id for c in chunks] == ["hr_doc:0", "hr_doc:1"]
        assert chunks[0].allowed_roles == ["exec", "finance"]
        assert (chunks[0].sensitivity, chunks[0].department, chunks[0].last_updated) == ("confidential", "HR", "2026-01-01")

    def test_headings_without_content_produce_no_chunk(self):
        assert chunk_blocks([Block("heading", "A", 1), Block("heading", "B", 2)], record()) == []


class TestFixedSizeBaseline:
    def test_windows_overlap_and_ignore_structure(self):
        rows = [["Tier", "Cap"]] + [[f"city{i}", "$1"] for i in range(30)]
        blocks = [Block("heading", "Lodging", 1), Block("table", rows=rows)]

        chunks = chunk_fixed(blocks, record(), size_words=20, overlap_words=5)

        assert len(chunks) > 3
        first, second = chunks[0].text.split(), chunks[1].text.split()
        assert first[-5:] == second[:5]  # the overlap
        assert all(c.heading_path == ["Travel Policy"] for c in chunks)  # no heading path
        assert not all(c.text.splitlines()[0].startswith("|") for c in chunks)  # table shredded into windows

    def test_short_document_is_one_chunk(self):
        assert len(chunk_fixed([Block("paragraph", "a b c")], record())) == 1


# ================================================================== ingest_directory
class TestIngestDirectory:
    def test_discovers_files_recursively_and_ignores_unsupported_types(self, docs_dir, write_manifest):
        (docs_dir / "hr").mkdir()
        (docs_dir / "hr" / "a.md").write_text("# A\n\n## S\n\ntext")
        (docs_dir / "b.txt").write_text("B Policy\n\n1. Overview\n\ntext here")
        (docs_dir / "image.png").write_bytes(b"\x89PNG")

        docs, _, report = ingest_directory(docs_dir, write_manifest({}))

        assert sorted(d.doc_id for d in docs) == ["a", "b"]
        assert report.documents == 2

    def test_manifest_metadata_is_applied_to_documents_and_chunks(self, docs_dir, write_manifest):
        (docs_dir / "fin.md").write_text("# Q3\n\n## Results\n\nRevenue was high.")
        manifest = write_manifest({"fin_q3": {"file": "fin.md", "title": "Q3 Report", "department": "Finance",
                                              "sensitivity": "restricted", "allowed_roles": ["finance", "exec"],
                                              "last_updated": "2026-10-14"}})

        docs, chunks, report = ingest_directory(docs_dir, manifest)

        assert docs[0].doc_id == "fin_q3" and docs[0].title == "Q3 Report"
        assert chunks[0].allowed_roles == ["exec", "finance"] and chunks[0].department == "Finance"
        assert chunks[0].heading_path == ["Q3 Report", "Results"]
        assert report.undeclared == []

    def test_one_corrupt_file_is_reported_and_does_not_stop_the_run(self, docs_dir, write_manifest):
        (docs_dir / "good.md").write_text("# G\n\n## S\n\ntext")
        (docs_dir / "bad.pdf").write_bytes(b"%PDF-1.4 not a real pdf")
        (docs_dir / "bad2.docx").write_bytes(b"not a zip")

        docs, _, report = ingest_directory(docs_dir, write_manifest({}))

        assert [d.doc_id for d in docs] == ["good"]
        assert len(report.failed) == 2

    def test_undeclared_documents_are_listed_and_restricted(self, docs_dir, write_manifest):
        (docs_dir / "a.md").write_text("# A\n\n## S\n\ntext")
        (docs_dir / "b.md").write_text("# B\n\n## S\n\ntext")
        manifest = write_manifest({"a": {"file": "a.md", "sensitivity": "public", "allowed_roles": ["intern", "employee", "manager", "hr", "finance", "legal", "exec"]}})

        docs, chunks, report = ingest_directory(docs_dir, manifest)

        assert report.undeclared == ["b"]
        b_chunks = [c for c in chunks if c.doc_id == "b"]
        assert b_chunks and all(c.allowed_roles == [] and c.sensitivity == "restricted" for c in b_chunks)

    def test_fs_tools_root_is_restored_afterwards(self, docs_dir, write_manifest, tmp_path):
        (docs_dir / "a.md").write_text("# A\n\n## S\n\ntext")
        fs_tools.set_root(tmp_path)

        ingest_directory(docs_dir, write_manifest({}))

        assert fs_tools.get_root() == tmp_path.resolve()

    def test_both_chunkers_are_selectable_and_unknown_is_rejected(self, docs_dir, write_manifest):
        (docs_dir / "a.md").write_text("# A\n\n## S\n\ntext " * 5)
        manifest = write_manifest({})

        assert ingest_directory(docs_dir, manifest, chunker="fixed")[1]
        with pytest.raises(ValueError):
            ingest_directory(docs_dir, manifest, chunker="semantic")

    def test_chunks_round_trip_through_jsonl(self, docs_dir, write_manifest, tmp_path):
        (docs_dir / "a.md").write_text("# A\n\n## S\n\ntext")
        _, chunks, _ = ingest_directory(docs_dir, write_manifest({}))

        rp.save_chunks(chunks, tmp_path / "out" / "chunks.jsonl")

        assert rp.load_chunks(tmp_path / "out" / "chunks.jsonl") == chunks


# ================================================================== the real dataset
DATASET_PRESENT = (PROJECT_ROOT / "data" / "manifest.json").exists()


@pytest.fixture(scope="module")
def ingested():
    result = ingest_directory()
    fs_tools.set_root(None)
    return result


@pytest.mark.skipif(not DATASET_PRESENT, reason="run scripts/generate_dataset.py first")
class TestRealDataset:

    def test_meets_the_brief_size_requirements(self, ingested):
        docs, chunks, report = ingested

        assert report.documents >= 30
        assert len([d for d in report.by_department if d != "Unassigned"]) >= 4
        assert set(report.by_file_type) == {"pdf", "docx", "md", "txt"}
        assert report.failed == [] and report.missing_files == []

    def test_every_document_produces_chunks_with_unique_ids(self, ingested):
        docs, chunks, _ = ingested

        assert {c.doc_id for c in chunks} == {d.doc_id for d in docs}
        assert len({c.chunk_id for c in chunks}) == len(chunks)

    def test_exactly_the_two_documents_without_rules_default_to_restricted(self, ingested):
        docs, chunks, report = ingested

        assert sorted(report.undeclared) == ["eng_unreviewed_pentest_notes", "untagged_draft_notes"]
        for chunk in chunks:
            if chunk.doc_id in report.undeclared:
                assert chunk.allowed_roles == [] and chunk.sensitivity == "restricted"
            else:
                assert chunk.allowed_roles, f"{chunk.chunk_id} has no allowed roles"

    def test_the_access_rules_have_no_review_warnings(self, ingested):
        assert ingested[2].warnings == []

    def test_restricted_finance_documents_are_not_readable_by_interns_or_employees(self, ingested):
        _, chunks, _ = ingested

        for chunk in chunks:
            if chunk.doc_id in ("fin_q3_revenue_report", "fin_board_investor_update", "legal_project_meridian"):
                assert not {"intern", "employee"} & set(chunk.allowed_roles)
        assert {c.doc_id for c in chunks if "finance" in c.allowed_roles and "intern" not in c.allowed_roles}

    def test_travel_policy_table_and_heading_path_survive_docx_loading(self, ingested):
        _, chunks, _ = ingested
        travel = [c for c in chunks if c.doc_id == "hr_travel_policy"]

        table = next(c for c in travel if c.kind == "table")
        assert table.heading_path == ["Travel and Expense Policy", "Lodging"]
        assert all(city in table.text for city in ("New York", "Chicago", "$320", "$240", "$170"))
        meals = next(c for c in travel if "$75 per day" in c.text)
        assert meals.heading_path_str == "Travel and Expense Policy > Meals"

    def test_secrets_appear_only_in_their_own_documents(self, ingested):
        _, chunks, _ = ingested
        secrets = json.loads((PROJECT_ROOT / "evals" / "secrets.json").read_text())

        for doc_id, markers in secrets.items():
            for marker in markers:
                owners = {c.doc_id for c in chunks if marker.lower() in c.text.lower()}
                assert owners == {doc_id}, f"{marker!r} found in {owners}, expected only {doc_id}"

    def test_structure_aware_chunks_are_more_coherent_than_fixed_windows(self, ingested):
        docs, structure_chunks, _ = ingested
        _, fixed_chunks, _ = ingest_directory(chunker="fixed")
        fs_tools.set_root(None)

        structure_tables = [c for c in structure_chunks if c.kind == "table"]
        for c in structure_tables:  # every table chunk holds exactly one whole table (one separator row)
            assert sum(1 for line in c.text.splitlines() if line.startswith("|---")) == 1
        assert all(len(c.heading_path) >= 2 for c in structure_chunks)  # always knows its section
        assert all(len(c.heading_path) == 1 for c in fixed_chunks)  # fixed windows know nothing
