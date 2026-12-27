"""Part A: ingestion and retrieval setup for the company-document RAG system.

This module turns a folder of company documents into chunks that carry their access rules.
The second half builds the access-controlled hybrid index (embeddings, vector store, BM25, rank fusion).

Pipeline
--------
    manifest.json  ->  access policy per document          (fail closed: undeclared = most restrictive)
    folder of docs ->  loader     -> blocks                 (headings, paragraphs, lists, tables)
                       chunker    -> structure-aware chunks (heading path attached, tables kept whole)

Design notes
------------
* **Access rules live with the data.** Every chunk carries ``department``, ``sensitivity`` and
  ``allowed_roles`` so retrieval can filter on them *before* any text is scored or shown to a model.
* **Fail closed.** A document with no declared access rules is ``restricted`` with *no* roles allowed.
  A typo in a role name raises an error instead of silently granting or dropping access.
* **Structure over windows.** Chunks follow the document's own headings. A table is never split in
  the middle of a row, and every chunk knows its heading path, e.g. ``Travel and Expense Policy > Meals``.
* **Milestone 1 tools.** File discovery and text extraction go through ``fs_tools`` (list_files /
  read_file). DOCX files are the one exception for content: ``read_file`` flattens them and moves
  table text to the end, so the loader walks the .docx body in order to keep headings and tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import uuid
import zlib
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fs_tools  # Milestone 1: sandboxed file tools
from llm_client import RateLimiter, call_with_retries

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- configuration
ROLES = ("intern", "employee", "manager", "hr", "finance", "legal", "exec")
SENSITIVITY_LEVELS = ("public", "internal", "confidential", "restricted")
DEFAULT_SENSITIVITY = "restricted"  # most restrictive level
DEFAULT_ALLOWED_ROLES: frozenset[str] = frozenset()  # most restrictive role set: nobody
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}

DEFAULT_MAX_WORDS = 200  # target size of a text chunk
DEFAULT_MAX_TABLE_WORDS = 300  # a table longer than this is split by rows (header repeated)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifest.json"


class IngestionError(Exception):
    """A document could not be loaded or chunked."""


class ManifestError(Exception):
    """The manifest is malformed (unknown role, bad sensitivity, duplicate id...)."""


# --------------------------------------------------------------------------- access policy
@dataclass(frozen=True)
class AccessPolicy:
    sensitivity: str
    allowed_roles: frozenset[str]
    declared: bool  # True only when the manifest gave BOTH sensitivity and allowed_roles


def policy_from_entry(entry: dict[str, Any] | None, doc_id: str = "?") -> AccessPolicy:
    """Build the access policy for one document.

    Missing rules never mean "open": a missing sensitivity becomes ``restricted`` and a missing
    ``allowed_roles`` becomes the empty set (nobody). Invalid values raise :class:`ManifestError`.
    """
    entry = entry or {}

    sensitivity = entry.get("sensitivity")
    if sensitivity is None:
        sensitivity_value, sensitivity_declared = DEFAULT_SENSITIVITY, False
    else:
        sensitivity_value, sensitivity_declared = str(sensitivity).strip().lower(), True
        if sensitivity_value not in SENSITIVITY_LEVELS:
            raise ManifestError(
                f"{doc_id}: unknown sensitivity {sensitivity!r}. Use one of {', '.join(SENSITIVITY_LEVELS)}."
            )

    raw_roles = entry.get("allowed_roles")
    if raw_roles is None:
        roles, roles_declared = DEFAULT_ALLOWED_ROLES, False
    else:
        if not isinstance(raw_roles, (list, tuple)):
            raise ManifestError(f"{doc_id}: allowed_roles must be a list.")
        cleaned = [str(r).strip().lower() for r in raw_roles]
        unknown = [r for r in cleaned if r not in ROLES]
        if unknown:
            raise ManifestError(f"{doc_id}: unknown role(s) {unknown}. Known roles: {', '.join(ROLES)}.")
        roles, roles_declared = frozenset(cleaned), True

    return AccessPolicy(sensitivity_value, roles, sensitivity_declared and roles_declared)


def policy_warnings(doc_id: str, policy: AccessPolicy) -> list[str]:
    """Spot suspicious combinations so a human can review them (never relaxes access)."""
    warnings = []
    if policy.sensitivity == "public" and policy.allowed_roles and set(ROLES) - policy.allowed_roles:
        warnings.append(f"{doc_id}: marked public but not readable by every role.")
    if policy.sensitivity in ("confidential", "restricted") and {"intern", "employee"} & policy.allowed_roles:
        warnings.append(f"{doc_id}: {policy.sensitivity} document is readable by intern/employee roles.")
    return warnings


def load_manifest(path: str | os.PathLike | None) -> dict[str, dict[str, Any]]:
    """Read ``{"documents": {doc_id: {...}}}``. A missing manifest means every document is undeclared."""
    if path is None or not Path(path).exists():
        logger.warning("No manifest found at %s: every document will default to restricted.", path)
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Manifest is not valid JSON: {exc}") from exc
    documents = data.get("documents")
    if not isinstance(documents, dict):
        raise ManifestError('Manifest must look like {"documents": {"doc_id": {...}}}.')
    return documents


# --------------------------------------------------------------------------- data classes
@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: frozenset[str]
    last_updated: str
    source_path: str
    file_type: str
    policy_declared: bool


@dataclass
class Block:
    """One structural element of a document."""

    kind: str  # "heading" | "paragraph" | "list" | "table"
    text: str = ""
    level: int = 0  # headings only: 1 is a top-level section
    rows: list[list[str]] = field(default_factory=list)  # tables only: first row is the header


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    last_updated: str
    heading_path: list[str]
    text: str
    kind: str  # "text" | "table"

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def heading_path_str(self) -> str:
        return " > ".join(self.heading_path)

    @property
    def contextual_text(self) -> str:
        """Heading path + text. This is what gets embedded and keyword-indexed, so a chunk
        that only says "$75 per day" still knows it is about meals in the travel policy."""
        return f"{self.heading_path_str}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id, "doc_id": self.doc_id, "index": self.index, "title": self.title,
            "department": self.department, "sensitivity": self.sensitivity,
            "allowed_roles": list(self.allowed_roles), "last_updated": self.last_updated,
            "heading_path": list(self.heading_path), "text": self.text, "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)


# --------------------------------------------------------------------------- parsing: markdown
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\S")
_TABLE_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_markdown(text: str) -> tuple[str | None, list[Block]]:
    """Markdown -> blocks. The first ``#`` heading is returned as the title guess too."""
    blocks: list[Block] = []
    lines = text.splitlines()
    paragraph: list[str] = []
    title: str | None = None
    i = 0

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(Block("paragraph", " ".join(paragraph)))
            paragraph.clear()

    while i < len(lines):
        stripped = lines[i].strip()
        heading = _MD_HEADING.match(stripped)
        if heading:
            flush_paragraph()
            level, heading_text = len(heading.group(1)), heading.group(2)
            if title is None and level == 1 and not blocks:
                title = heading_text  # a leading "# ..." is the document title, not a section
            else:
                blocks.append(Block("heading", heading_text, level=level))
        elif stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = _split_table_row(lines[i])
                if not all(_TABLE_SEPARATOR_CELL.match(c) for c in cells):  # skip |---|---|
                    rows.append(cells)
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        elif _LIST_ITEM.match(lines[i]):
            flush_paragraph()
            items = []
            while i < len(lines) and (_LIST_ITEM.match(lines[i]) or (lines[i].startswith("  ") and lines[i].strip())):
                items.append(lines[i].strip() if _LIST_ITEM.match(lines[i]) else items.pop() + " " + lines[i].strip())
                i += 1
            blocks.append(Block("list", "\n".join(items)))
            continue
        elif not stripped:
            flush_paragraph()
        else:
            paragraph.append(stripped)
        i += 1
    flush_paragraph()
    return title, blocks


# --------------------------------------------------------------------------- parsing: plain text / PDF
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][^\n]{1,78})$")


def _numbered_heading(line: str) -> tuple[int, str] | None:
    """'2.1 Meals' -> (2, 'Meals'). Sentences and list items are rejected: a heading is short and
    does not end like a sentence."""
    match = _NUMBERED_HEADING.match(line)
    if not match:
        return None
    text = match.group(2).strip()
    if text.endswith((".", ":", ";", ",")) or len(text.split()) > 12:
        return None
    return match.group(1).count(".") + 1, text


def parse_plain_text(text: str) -> tuple[str | None, list[Block]]:
    """TXT and PDF text -> blocks, using layout heuristics (numbered or ALL-CAPS headings, ' | '
    separated table rows, '-' bullets). The first short line is taken as the title."""
    lines = [line.rstrip() for line in text.splitlines()]
    blocks: list[Block] = []
    paragraph: list[str] = []
    title: str | None = None

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(Block("paragraph", " ".join(paragraph)))
            paragraph.clear()

    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None:
        candidate = lines[first].strip()
        if len(candidate) <= 100 and not _numbered_heading(candidate) and not candidate.endswith("."):
            title, first = candidate, first + 1
        else:
            first = 0
    else:
        first = 0

    i = first
    while i < len(lines):
        stripped = lines[i].strip()
        heading = _numbered_heading(stripped)
        if not stripped:
            flush_paragraph()
        elif heading:
            flush_paragraph()
            blocks.append(Block("heading", heading[1], level=heading[0]))
        elif stripped.isupper() and 3 <= len(stripped) <= 60 and any(c.isalpha() for c in stripped):
            flush_paragraph()
            blocks.append(Block("heading", stripped.title(), level=1))
        elif " | " in stripped:
            flush_paragraph()
            rows = []
            while i < len(lines) and " | " in lines[i]:
                rows.append([c.strip() for c in lines[i].split("|")])
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        elif stripped.startswith(("- ", "* ")):
            flush_paragraph()
            items = []
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ")):
                items.append(lines[i].strip())
                i += 1
            blocks.append(Block("list", "\n".join(items)))
            continue
        else:
            paragraph.append(stripped)
        i += 1
    flush_paragraph()
    return title, blocks


# --------------------------------------------------------------------------- parsing: docx
def parse_docx(path: Path) -> tuple[str | None, list[Block]]:
    """Walk a .docx body in order so headings stay attached to their own paragraphs and tables."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    blocks: list[Block] = []
    list_items: list[str] = []
    title: str | None = None

    def flush_list() -> None:
        if list_items:
            blocks.append(Block("list", "\n".join(f"- {item}" for item in list_items)))
            list_items.clear()

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            heading = re.match(r"Heading (\d)", style)
            if style == "Title":
                flush_list()
                title = title or text
            elif heading:
                flush_list()
                blocks.append(Block("heading", text, level=int(heading.group(1))))
            elif style.startswith("List"):
                list_items.append(text)
            else:
                flush_list()
                blocks.append(Block("paragraph", text))
        elif tag == "tbl":
            flush_list()
            table = Table(child, document)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            blocks.append(Block("table", rows=rows))
    flush_list()
    return title, blocks


def load_blocks(rel_path: str) -> tuple[str | None, list[Block], str]:
    """Read one document through the Milestone 1 tools and return (title guess, blocks, file type)."""
    result = fs_tools.read_file(rel_path)
    if not result["success"]:
        raise IngestionError(f"{rel_path}: {result['error']}")
    file_type = result["metadata"]["file_type"]
    if result["metadata"].get("warning"):
        raise IngestionError(f"{rel_path}: {result['metadata']['warning']}")

    if file_type == "docx":
        path = fs_tools.get_root() / result["filepath"]  # path already validated by the sandbox
        try:
            title, blocks = parse_docx(path)
        except Exception as exc:
            raise IngestionError(f"{rel_path}: could not read the .docx structure: {exc}") from exc
    elif file_type == "md":
        title, blocks = parse_markdown(result["content"])
    else:  # txt and pdf share the plain-text heuristics
        title, blocks = parse_plain_text(result["content"])
    return title, blocks, file_type


# --------------------------------------------------------------------------- chunking
def _words(text: str) -> int:
    return len(text.split())


def _normalise(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def table_to_text(rows: list[list[str]]) -> str:
    """Render a table as pipe-delimited lines (header, separator, rows)."""
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "|" + "|".join("---" for _ in range(width)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join(lines)


def _split_oversized(text: str, kind: str, max_words: int) -> list[str]:
    """Split one very long block at natural boundaries: list items, then sentences."""
    pieces = text.split("\n") if kind == "list" else re.split(r"(?<=[.!?])\s+", text)
    out, current, count = [], [], 0
    for piece in pieces:
        w = _words(piece)
        if current and count + w > max_words:
            out.append(("\n" if kind == "list" else " ").join(current))
            current, count = [], 0
        current.append(piece)
        count += w
    if current:
        out.append(("\n" if kind == "list" else " ").join(current))
    return out


def _split_table(rows: list[list[str]], max_words: int) -> list[list[list[str]]]:
    """Split a long table by rows, repeating the header row in every part."""
    if _words(table_to_text(rows)) <= max_words or len(rows) <= 2:
        return [rows]
    header, body = rows[0], rows[1:]
    parts, current, count = [], [], _words(" ".join(header))
    for row in body:
        w = _words(" ".join(row))
        if current and count + w > max_words:
            parts.append([header] + current)
            current, count = [], _words(" ".join(header))
        current.append(row)
        count += w
    if current:
        parts.append([header] + current)
    return parts


def chunk_blocks(
    blocks: list[Block],
    doc: DocumentRecord,
    max_words: int = DEFAULT_MAX_WORDS,
    max_table_words: int = DEFAULT_MAX_TABLE_WORDS,
) -> list[Chunk]:
    """Structure-aware chunking.

    * A heading starts a new section; the heading path (document title > h1 > h2 ...) is attached
      to every chunk made from it.
    * Paragraphs and lists are packed together up to ``max_words``, never across a heading.
    * A table becomes its own chunk, so it is never cut mid-row. If a table is very long it is split
      by rows with the header repeated. A short lead-in line ending in ":" stays with its table.
    """
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []
    pending: list[Block] = []

    def add(text: str, kind: str) -> None:
        index = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{index}", doc_id=doc.doc_id, index=index, title=doc.title,
                department=doc.department, sensitivity=doc.sensitivity,
                allowed_roles=sorted(doc.allowed_roles), last_updated=doc.last_updated,
                heading_path=[doc.title] + [t for _, t in stack], text=text, kind=kind,
            )
        )

    def flush_text() -> None:
        current: list[str] = []
        count = 0

        def emit() -> None:
            nonlocal current, count
            if current:
                add("\n\n".join(current), "text")
                current, count = [], 0

        for block in pending:
            pieces = [block.text] if _words(block.text) <= max_words else _split_oversized(block.text, block.kind, max_words)
            for piece in pieces:
                w = _words(piece)
                if current and count + w > max_words:
                    emit()
                current.append(piece)
                count += w
        emit()
        pending.clear()

    for block in blocks:
        if block.kind == "heading":
            if not stack and _normalise(block.text) == _normalise(doc.title):
                continue  # a leading heading that just repeats the document title
            flush_text()
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text))
        elif block.kind == "table":
            lead_in = ""
            if pending and pending[-1].kind == "paragraph" and pending[-1].text.endswith(":") and _words(pending[-1].text) <= 40:
                lead_in = pending.pop().text + "\n"
            flush_text()
            for part in _split_table(block.rows, max_table_words):
                add(lead_in + table_to_text(part), "table")
        else:
            pending.append(block)
    flush_text()
    return chunks


def chunk_fixed(blocks: list[Block], doc: DocumentRecord, size_words: int = 120, overlap_words: int = 20) -> list[Chunk]:
    """Baseline for comparison: slide a fixed-size word window over the flattened text, ignoring
    structure. Headings become plain words, tables are cut wherever the window ends."""
    parts: list[str] = []
    for block in blocks:
        parts.append(table_to_text(block.rows) if block.kind == "table" else block.text)
    words = " ".join(parts).split()
    step = max(1, size_words - overlap_words)
    chunks: list[Chunk] = []
    for start in range(0, max(len(words), 1), step):
        window = words[start:start + size_words]
        if not window:
            break
        index = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{index}", doc_id=doc.doc_id, index=index, title=doc.title,
                department=doc.department, sensitivity=doc.sensitivity,
                allowed_roles=sorted(doc.allowed_roles), last_updated=doc.last_updated,
                heading_path=[doc.title], text=" ".join(window), kind="text",
            )
        )
        if start + size_words >= len(words):
            break
    return chunks


# --------------------------------------------------------------------------- ingestion
@dataclass
class IngestionReport:
    documents: int = 0
    chunks: int = 0
    by_department: dict[str, int] = field(default_factory=dict)
    by_sensitivity: dict[str, int] = field(default_factory=dict)
    by_file_type: dict[str, int] = field(default_factory=dict)
    by_chunk_kind: dict[str, int] = field(default_factory=dict)
    undeclared: list[str] = field(default_factory=list)  # defaulted to restricted / nobody
    missing_files: list[str] = field(default_factory=list)  # in the manifest, not on disk
    failed: list[str] = field(default_factory=list)  # could not be loaded
    warnings: list[str] = field(default_factory=list)
    avg_chunk_words: float = 0.0


def _discover(docs_dir: Path) -> list[str]:
    """Relative paths of every supported file under docs_dir, found with the Milestone 1 list_files tool."""
    found: list[str] = []
    for dirpath, dirnames, _ in os.walk(docs_dir):
        dirnames.sort()
        rel = Path(dirpath).relative_to(docs_dir).as_posix()
        for entry in fs_tools.list_files(rel):
            if entry["extension"] in SUPPORTED_EXTENSIONS:
                found.append(entry["path"])
    return sorted(found)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def ingest_directory(
    docs_dir: str | os.PathLike = DEFAULT_DOCS_DIR,
    manifest_path: str | os.PathLike | None = DEFAULT_MANIFEST,
    chunker: str = "structure",
    max_words: int = DEFAULT_MAX_WORDS,
    fixed_words: int = 120,
    fixed_overlap: int = 20,
) -> tuple[list[DocumentRecord], list[Chunk], IngestionReport]:
    """Load, classify and chunk every document under ``docs_dir``.

    ``chunker`` is "structure" (default) or "fixed" (the baseline used in the experiments; its window
    size and overlap are ``fixed_words`` and ``fixed_overlap``).
    One unreadable file is reported in ``report.failed`` and skipped; it does not stop the run.
    """
    if chunker not in ("structure", "fixed"):
        raise ValueError("chunker must be 'structure' or 'fixed'")
    docs_dir = Path(docs_dir).resolve()
    manifest = load_manifest(manifest_path)
    report = IngestionReport()

    previous_root = fs_tools.get_root()
    fs_tools.set_root(docs_dir)
    try:
        files = _discover(docs_dir)
        file_to_id: dict[str, str] = {}
        for doc_id, entry in manifest.items():
            if "file" not in entry:
                raise ManifestError(f"{doc_id}: manifest entry has no 'file'.")
            if entry["file"] in file_to_id:
                raise ManifestError(f"{entry['file']} is listed twice in the manifest.")
            file_to_id[entry["file"]] = doc_id
        report.missing_files = sorted(f for f in file_to_id if f not in files)

        records: list[DocumentRecord] = []
        chunks: list[Chunk] = []
        seen_ids: set[str] = set()
        for rel_path in files:
            doc_id = file_to_id.get(rel_path) or _slug(Path(rel_path).stem)
            if doc_id in seen_ids:
                raise ManifestError(f"Duplicate document id '{doc_id}' ({rel_path}).")
            seen_ids.add(doc_id)
            entry = manifest.get(doc_id)

            policy = policy_from_entry(entry, doc_id)
            report.warnings += policy_warnings(doc_id, policy)
            if not policy.declared:
                report.undeclared.append(doc_id)

            try:
                title_guess, blocks, file_type = load_blocks(rel_path)
            except IngestionError as exc:
                report.failed.append(str(exc))
                continue

            title = (entry or {}).get("title") or title_guess or doc_id.replace("_", " ").title()
            record = DocumentRecord(
                doc_id=doc_id, title=title,
                department=(entry or {}).get("department", "Unassigned"),
                sensitivity=policy.sensitivity, allowed_roles=policy.allowed_roles,
                last_updated=(entry or {}).get("last_updated", "unknown"),
                source_path=rel_path, file_type=file_type, policy_declared=policy.declared,
            )
            records.append(record)
            made = chunk_blocks(blocks, record, max_words) if chunker == "structure" else chunk_fixed(blocks, record, fixed_words, fixed_overlap)
            if not made:
                report.warnings.append(f"{doc_id}: produced no chunks.")
            chunks.extend(made)
    finally:
        fs_tools.set_root(previous_root)

    report.documents, report.chunks = len(records), len(chunks)
    report.by_department = dict(Counter(r.department for r in records))
    report.by_sensitivity = dict(Counter(r.sensitivity for r in records))
    report.by_file_type = dict(Counter(r.file_type for r in records))
    report.by_chunk_kind = dict(Counter(c.kind for c in chunks))
    report.avg_chunk_words = round(sum(c.word_count for c in chunks) / len(chunks), 1) if chunks else 0.0
    return records, chunks, report


def save_chunks(chunks: list[Chunk], path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: str | os.PathLike) -> list[Chunk]:
    with open(path, encoding="utf-8") as handle:
        return [Chunk.from_dict(json.loads(line)) for line in handle if line.strip()]


# --------------------------------------------------------------------------- tokenizing and BM25
class ConfigError(Exception):
    """Missing or invalid configuration (API key, backend name...)."""


class UnknownRoleError(ValueError):
    """The caller's role is not one of ROLES. Retrieval refuses rather than guessing."""


class AccessViolationError(RuntimeError):
    """A result the role may not read reached the Python side. Should never happen; fail closed."""


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model than the one now configured."""


STOPWORDS = frozenset(
    "a an the and or but of to in on at for from by with without as is are was were be been being "
    "do does did have has had it its this that these those i you he she we they my your our their "
    "what which who whom whose when where why how can could should would will may might must shall "
    "about into over under per than then there here if not no so such also any all each other much many while during".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def stem(token: str) -> str:
    """A deliberately tiny suffix stripper (policies -> policy, meals -> meal, matches -> match). It is
    symmetric: queries and documents go through the same function, so consistency matters more than linguistics."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and not (len(t) == 1 and t.isalpha())]


class BM25Index:
    """Okapi BM25 over a fixed list of documents (written out in full so the maths is visible)."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(tokenized_docs)
        self.lengths = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.lengths) / self.n if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for doc_index, tokens in enumerate(tokenized_docs):
            for term, tf in Counter(tokens).items():
                self.postings.setdefault(term, []).append((doc_index, tf))
        self.idf = {
            term: math.log(1 + (self.n - len(posts) + 0.5) / (len(posts) + 0.5))
            for term, posts in self.postings.items()
        }

    def scores(self, query_tokens: list[str]) -> dict[int, float]:
        """Score of every document that shares at least one term with the query."""
        out: dict[int, float] = {}
        for term in set(query_tokens):
            for doc_index, tf in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.lengths[doc_index] / (self.avgdl or 1.0)
                out[doc_index] = out.get(doc_index, 0.0) + self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Combine ranked lists of ids: each list adds 1 / (k + rank) to an id's score (rank starts at 1).
    It needs no score normalisation, which is why it suits mixing BM25 scores with cosine similarities."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


# --------------------------------------------------------------------------- embeddings
class Embedder(ABC):
    name: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder(Embedder):
    """Offline, deterministic embedding: hashed word, word-pair and character-trigram features.

    It needs no download and no API key, so tests and CI are free and reproducible. It captures
    lexical similarity (including word forms), not real meaning, so use a real model for the
    headline results.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[tuple[str, float]]:
        tokens = tokenize(text)
        feats = [(t, 1.0) for t in tokens] + [(f"{a}_{b}", 0.7) for a, b in zip(tokens, tokens[1:])]
        for token in tokens:
            padded = f"#{token}#"
            feats += [(padded[i:i + 3], 0.3) for i in range(len(padded) - 2)]
        return feats

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for feature, weight in self._features(text):
                h = zlib.crc32(feature.encode("utf-8"))
                vec[h % self.dim] += weight if (h >> 16) & 1 else -weight
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append([x / norm for x in vec])
        return vectors


class OpenAICompatibleEmbedder(Embedder):
    """Any service exposing the OpenAI embeddings API: OpenAI, and Gemini through its OpenAI-compatible
    endpoint. Calls are batched, paced and retried (see llm_client)."""

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None, name: str | None = None,
                 batch_size: int = 32, min_interval_s: float = 0.0, client: Any = None):
        self.model = model
        self.name = name or f"openai-compatible:{model}"
        self.batch_size = batch_size
        self.limiter = RateLimiter(min_interval_s)
        if client is None:
            from openai import OpenAI  # imported lazily: only needed for this backend

            client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0, max_retries=0)
        self.client = client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            # encoding_format="float" is explicit: the SDK would otherwise ask for base64, which not
            # every OpenAI-compatible service supports.
            response = call_with_retries(
                lambda: self.client.embeddings.create(model=self.model, input=batch, encoding_format="float"),
                limiter=self.limiter,
            )
            ordered = sorted(
    response.data,
    key=lambda item: (
        item.index is None,
        item.index if item.index is not None else 0
    )
)
            if len(ordered) != len(batch):
                raise RuntimeError(f"Embedding API returned {len(ordered)} vectors for {len(batch)} texts.")
            vectors += [list(item.embedding) for item in ordered]
        return vectors


class ChromaDefaultEmbedder(Embedder):
    """Chroma's built-in local model (all-MiniLM-L6-v2 via ONNX). Free and needs no key, but it
    downloads the model on first use."""

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()
        self.name = "chroma-default:all-MiniLM-L6-v2"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vec] for vec in self._fn(texts)]


class CachingEmbedder(Embedder):
    """Stores every embedding on disk (SQLite) keyed by model and text, so re-running the index, the
    notebook or the evals never pays for the same text twice. Important on a rate-limited free tier."""

    def __init__(self, inner: Embedder, path: str | os.PathLike):
        self.inner = inner
        self.name = inner.name
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec TEXT NOT NULL)")
        self.hits = self.misses = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.inner.name}\x00{text}".encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        found: dict[str, list[float]] = {}
        for key in set(keys):
            row = self._db.execute("SELECT vec FROM emb WHERE key = ?", (key,)).fetchone()
            if row:
                found[key] = json.loads(row[0])
        missing = [(k, t) for k, t in dict.fromkeys(zip(keys, texts)) if k not in found]
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        if missing:
            fresh = self.inner.embed_documents([t for _, t in missing])
            with self._db:
                for (key, _), vec in zip(missing, fresh):
                    found[key] = vec
                    self._db.execute("INSERT OR REPLACE INTO emb VALUES (?, ?)", (key, json.dumps(vec)))
        return [found[k] for k in keys]


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CACHE_PATH = PROJECT_ROOT / ".cache" / "embeddings.sqlite"


def build_embedder(backend: str | None = None, cache_path: str | os.PathLike | None = DEFAULT_CACHE_PATH) -> Embedder:
    """Create an embedder from the backend name or the EMBEDDING_BACKEND variable.

    gemini (default when GEMINI_API_KEY is set) | openai | chroma-default | hashing (offline)
    """
    env = os.environ
    backend = (backend or env.get("EMBEDDING_BACKEND") or ("gemini" if env.get("GEMINI_API_KEY") else "hashing")).strip().lower()
    if backend == "hashing":
        return HashingEmbedder()  # free and instant: no cache needed

    if backend == "gemini":
        if not env.get("GEMINI_API_KEY"):
            raise ConfigError("GEMINI_API_KEY is not set. Add it to your .env file.")
        model = env.get("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL)
        inner: Embedder = OpenAICompatibleEmbedder(
            model, env["GEMINI_API_KEY"], env.get("GEMINI_BASE_URL", GEMINI_BASE_URL), name=f"gemini:{model}",
            min_interval_s=float(env.get("EMBEDDING_MIN_INTERVAL_S", "0.7")),
        )
    elif backend == "openai":
        if not env.get("OPENAI_API_KEY"):
            raise ConfigError("OPENAI_API_KEY is not set. Add it to your .env file.")
        model = env.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        inner = OpenAICompatibleEmbedder(model, env["OPENAI_API_KEY"], name=f"openai:{model}")
    elif backend == "chroma-default":
        inner = ChromaDefaultEmbedder()
    else:
        raise ConfigError(f"Unknown embedding backend '{backend}'. Use gemini, openai, chroma-default or hashing.")
    return CachingEmbedder(inner, cache_path) if cache_path else inner


# --------------------------------------------------------------------------- vector store with access filtering
def chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    """Flat metadata stored next to each vector. The role flags (role_finance=True, ...) are what the
    access filter runs on, inside the vector database query."""
    meta: dict[str, Any] = {
        "doc_id": chunk.doc_id, "title": chunk.title, "department": chunk.department,
        "sensitivity": chunk.sensitivity, "last_updated": chunk.last_updated,
        "kind": chunk.kind, "heading_path": chunk.heading_path_str,
    }
    for role in ROLES:
        meta[f"role_{role}"] = role in chunk.allowed_roles
    return meta


class ChromaStore:
    """ChromaDB collection (cosine distance). With ``path=None`` it is in memory (tests, offline evals)."""

    def __init__(self, path: str | os.PathLike | None = None, collection: str | None = None):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path)) if path else chromadb.EphemeralClient()
        self.name = collection or ("company_docs" if path else f"company_docs_{uuid.uuid4().hex[:8]}")
        self.collection = None

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.name)
        except Exception:  # collection did not exist yet
            pass
        self.collection = self.client.create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def open(self) -> None:
        self.collection = self.client.get_collection(self.name)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for start in range(0, len(chunks), 500):
            part = slice(start, start + 500)
            self.collection.add(
                ids=[c.chunk_id for c in chunks[part]], documents=[c.text for c in chunks[part]],
                embeddings=embeddings[part], metadatas=[chunk_metadata(c) for c in chunks[part]],
            )

    def query(self, embedding: list[float], role: str, n: int) -> list[tuple[str, float]]:
        """Nearest chunks the role may read. The filter runs inside the vector search, so a chunk the
        role may not read is never a candidate. Returns (chunk_id, cosine similarity)."""
        result = self.collection.query(
            query_embeddings=[embedding], n_results=max(1, n), where={f"role_{role}": True}, include=["distances"],
        )
        return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]

    def count(self) -> int:
        return self.collection.count()


# --------------------------------------------------------------------------- the hybrid index
DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 20  # how many results each ranker contributes before fusion
SEARCH_MODES = ("hybrid", "semantic", "keyword")


@dataclass
class Hit:
    chunk: Chunk
    semantic_score: float | None
    keyword_score: float | None
    semantic_rank: int | None
    keyword_rank: int | None
    fused_score: float

    def to_trace(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id, "heading_path": self.chunk.heading_path_str,
            "semantic_score": None if self.semantic_score is None else round(self.semantic_score, 4),
            "keyword_score": None if self.keyword_score is None else round(self.keyword_score, 4),
            "semantic_rank": self.semantic_rank, "keyword_rank": self.keyword_rank,
            "fused_score": round(self.fused_score, 5),
        }


@dataclass
class SearchResult:
    query: str
    role: str
    mode: str
    k: int
    filters: dict[str, Any]
    hits: list[Hit]
    timings_ms: dict[str, float]


class RagIndex:
    """Chunks + vector store + one BM25 index per role.

    Why one BM25 index *per role*: BM25 scores depend on corpus statistics (how rare a word is, the
    average length). If a single index covered every chunk, restricted documents would still shift the
    scores of the documents an intern can see. Building each role's index from only that role's chunks
    means restricted text influences nothing a role can observe.
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder, store: ChromaStore,
                 rrf_k: int = DEFAULT_RRF_K, candidates: int = DEFAULT_CANDIDATES, meta: dict[str, Any] | None = None):
        self.chunks, self.embedder, self.store = chunks, embedder, store
        self.rrf_k, self.candidates = rrf_k, candidates
        self.meta = meta or {}
        self.by_id = {c.chunk_id: c for c in chunks}
        self.partitions: dict[str, tuple[list[Chunk], BM25Index]] = {}
        for role in ROLES:
            visible = [c for c in chunks if role in c.allowed_roles]
            self.partitions[role] = (visible, BM25Index([tokenize(c.contextual_text) for c in visible]))

    # ---- building and opening
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, persist_dir: str | os.PathLike | None = None,
              chunker: str = "structure", **kwargs: Any) -> "RagIndex":
        store = ChromaStore(Path(persist_dir) / "chroma" if persist_dir else None)
        store.reset()
        store.add(chunks, embedder.embed_documents([c.contextual_text for c in chunks]))
        meta = {"embedder": embedder.name, "chunker": chunker, "chunks": len(chunks),
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if persist_dir:
            save_chunks(chunks, Path(persist_dir) / "chunks.jsonl")
            (Path(persist_dir) / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return cls(chunks, embedder, store, meta=meta, **kwargs)

    @classmethod
    def open(cls, persist_dir: str | os.PathLike, embedder: Embedder, **kwargs: Any) -> "RagIndex":
        persist_dir = Path(persist_dir)
        meta_path = persist_dir / "index_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No index in {persist_dir}. Build one with: python rag_pipeline.py index")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise IndexMismatchError(
                f"The index was built with '{meta['embedder']}' but the current embedder is '{embedder.name}'. "
                "Query and chunk vectors must come from the same model: rebuild the index or switch back."
            )
        store = ChromaStore(persist_dir / "chroma")
        store.open()
        return cls(load_chunks(persist_dir / "chunks.jsonl"), embedder, store, meta=meta, **kwargs)

    # ---- searching
    def search(self, query: str, role: str, k: int = DEFAULT_TOP_K, mode: str = "hybrid") -> SearchResult:
        if role not in ROLES:
            raise UnknownRoleError(f"Unknown role {role!r}. Known roles: {', '.join(ROLES)}.")
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        timings = {"embed_ms": 0.0, "vector_search_ms": 0.0, "keyword_search_ms": 0.0, "fusion_ms": 0.0}
        filters = {"role": role, "vector_where": {f"role_{role}": True}, "keyword_index": f"bm25[{role}]",
                   "readable_chunks": len(self.partitions[role][0])}

        semantic: list[tuple[str, float]] = []
        if mode in ("hybrid", "semantic"):
            t = time.perf_counter()
            vector = self.embedder.embed_query(query)
            timings["embed_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            semantic = self.store.query(vector, role, self.candidates)
            timings["vector_search_ms"] = (time.perf_counter() - t) * 1000

        keyword: list[tuple[str, float]] = []
        if mode in ("hybrid", "keyword"):
            t = time.perf_counter()
            visible, bm25 = self.partitions[role]
            scored = sorted(bm25.scores(tokenize(query)).items(), key=lambda kv: (-kv[1], kv[0]))
            keyword = [(visible[i].chunk_id, score) for i, score in scored[: self.candidates]]
            timings["keyword_search_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        sem_rank = {cid: r for r, (cid, _) in enumerate(semantic, 1)}
        key_rank = {cid: r for r, (cid, _) in enumerate(keyword, 1)}
        sem_score, key_score = dict(semantic), dict(keyword)
        fused = reciprocal_rank_fusion([[c for c, _ in semantic], [c for c, _ in keyword]], self.rrf_k)
        ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
        hits = [Hit(self.by_id[cid], sem_score.get(cid), key_score.get(cid), sem_rank.get(cid), key_rank.get(cid), fused[cid])
                for cid in ordered]
        timings["fusion_ms"] = (time.perf_counter() - t) * 1000

        for hit in hits:  # defence in depth: the filters above should already guarantee this
            if role not in hit.chunk.allowed_roles:
                raise AccessViolationError(f"{hit.chunk.chunk_id} is not readable by role '{role}'.")
        return SearchResult(query, role, mode, k, filters, hits, {k_: round(v, 3) for k_, v in timings.items()})


# --------------------------------------------------------------------------- command line
def print_report(report: IngestionReport) -> None:
    print(f"documents: {report.documents}   chunks: {report.chunks}   avg words per chunk: {report.avg_chunk_words}")
    print(f"by department : {report.by_department}")
    print(f"by sensitivity: {report.by_sensitivity}")
    print(f"by file type  : {report.by_file_type}")
    print(f"by chunk kind : {report.by_chunk_kind}")
    if report.undeclared:
        print(f"DEFAULTED TO RESTRICTED (no complete access rules): {report.undeclared}")
    for label, items in (("missing files", report.missing_files), ("failed", report.failed), ("warnings", report.warnings)):
        for item in items:
            print(f"{label}: {item}")


DEFAULT_INDEX_DIR = PROJECT_ROOT / "chroma_db"


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description="Ingest company documents and search them with role-based access.")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Load, classify and chunk the documents and print a report.")
    ingest.add_argument("--docs", default=str(DEFAULT_DOCS_DIR))
    ingest.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ingest.add_argument("--chunker", choices=["structure", "fixed"], default="structure")
    ingest.add_argument("--out", help="Write the chunks to this JSONL file.")

    index = sub.add_parser("index", help="Embed the chunks and build the searchable index.")
    index.add_argument("--docs", default=str(DEFAULT_DOCS_DIR))
    index.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    index.add_argument("--chunker", choices=["structure", "fixed"], default="structure")
    index.add_argument("--embedder", help="gemini | openai | chroma-default | hashing (default: from environment)")
    index.add_argument("--out", default=str(DEFAULT_INDEX_DIR))

    search = sub.add_parser("search", help="Search the index as a given role.")
    search.add_argument("query")
    search.add_argument("--role", required=True, choices=ROLES)
    search.add_argument("-k", type=int, default=DEFAULT_TOP_K)
    search.add_argument("--mode", choices=SEARCH_MODES, default="hybrid")
    search.add_argument("--embedder")
    search.add_argument("--index", default=str(DEFAULT_INDEX_DIR))
    args = parser.parse_args(argv)

    try:
        if args.command == "ingest":
            _, chunks, report = ingest_directory(args.docs, args.manifest, args.chunker)
            print_report(report)
            if args.out:
                save_chunks(chunks, args.out)
                print(f"wrote {len(chunks)} chunks to {args.out}")
            return 1 if report.failed else 0

        if args.command == "index":
            _, chunks, report = ingest_directory(args.docs, args.manifest, args.chunker)
            print_report(report)
            if report.failed:
                return 1
            embedder = build_embedder(args.embedder)
            print(f"embedding {len(chunks)} chunks with {embedder.name} ...")
            idx = RagIndex.build(chunks, embedder, args.out, chunker=args.chunker)
            print(f"index built in {args.out}: {idx.store.count()} vectors")
            return 0

        idx = RagIndex.open(args.index, build_embedder(args.embedder))
        result = idx.search(args.query, args.role, args.k, args.mode)
        print(f"role={result.role} mode={result.mode} readable chunks={result.filters['readable_chunks']}")
        for rank, hit in enumerate(result.hits, 1):
            print(f"{rank}. [{hit.chunk.chunk_id}] {hit.chunk.heading_path_str}  (fused {hit.fused_score:.4f}, "
                  f"semantic {hit.semantic_score if hit.semantic_score is None else round(hit.semantic_score, 3)}, "
                  f"keyword {hit.keyword_score if hit.keyword_score is None else round(hit.keyword_score, 2)})")
            print(f"   {hit.chunk.text[:140].replace(chr(10), ' ')}")
        if not result.hits:
            print("no results")
        return 0
    except (ConfigError, IndexMismatchError, FileNotFoundError, UnknownRoleError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
