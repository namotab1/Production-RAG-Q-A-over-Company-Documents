# Production RAG Q&A over Company Documents

A question-answering system over company documents built the way production teams build it:

- **Hybrid search** that combines keyword search (BM25) with semantic search (embeddings in ChromaDB), merged with reciprocal rank fusion.
- **Cited answers**: every claim carries a `[n]` citation to a document and chunk, and the system says *"I don't have enough information"* instead of guessing.
- **Permissions enforced inside retrieval**: a finance document can never reach an intern's prompt, answer, citation or trace.
- **A trace for every answer** (`trace_id` returned with the answer).
- **An eval suite that runs in CI** and fails the build on a quality drop or a single permission leak.

Demo video: _add your link here_

## How a question flows

```
question + user_role
        |
        v
  role check (unknown role -> refusal)
        |
        v
  +-------------------- retrieval: the access filter runs INSIDE each search --------------------+
  |  semantic: embed question -> ChromaDB query  where role_<role> = true                        |
  |  keyword : BM25 index built ONLY from the chunks this role may read                          |
  |  fuse both rankings with reciprocal rank fusion -> top K = 5 chunks                          |
  +-----------------------------------------------------------------------------------------------+
        |
        v
  prompt (numbered passages [1]..[5])  ->  answer generator (Gemini, or offline extractive)
        |
        v
  code checks the answer: drop uncited sentences, remove invalid citation numbers,
  block any number the cited passage does not contain  ->  nothing left? refuse
        |
        v
  JSON answer + citations + trace_id          (full trace saved to traces/traces.jsonl)
```

## Project structure

```
rag-qa/
├── rag_pipeline.py        # Part A: loaders, structure-aware chunking, access policy, embeddings,
│                          #   ChromaDB store, BM25, reciprocal rank fusion, hybrid index, CLI
├── qa_engine.py           # Part B: cited answers, refusals, number checks, tracing, CLI
├── llm_client.py          # request pacing and retries for rate-limited APIs
├── fs_tools.py            # file tools from Milestone 1 (used to list and read documents)
├── evals/
│   ├── questions.json     # 49 eval questions (30 answerable, 13 permission traps, 6 unanswerable)
│   ├── metrics.py         # recall@K, MRR, correctness, citations, faithfulness, leak detection, latency
│   ├── run_evals.py       # runs the suite, writes results, fails on a missed threshold or any leak
│   ├── thresholds.json    # CI thresholds (offline mode)
│   ├── thresholds.live.json
│   ├── secrets.json       # canary facts from restricted documents, used to detect leaks
│   └── results/           # latest metrics table and JSON
├── data/
│   ├── documents/         # 38 documents: HR, Finance, Legal, Engineering, IT (md, docx, pdf, txt)
│   └── manifest.json      # department, sensitivity, allowed_roles and date for each document
├── notebooks/experiments.ipynb   # chunking, search-mode and failure analysis experiments
├── scripts/generate_dataset.py   # recreates the dataset
├── scripts/check_gemini.py       # checks your key and finds the model names it can use
├── tests/                 # 127 tests
└── .github/workflows/evals.yml   # CI: unit tests + eval suite on every pull request
```

## Setup

Requires Python 3.10 or newer.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env            # macOS / Linux: cp .env.example .env
```

Add your Gemini key to `.env` (`GEMINI_API_KEY=...`), then check it and find the model names your key can use:

```powershell
python scripts/check_gemini.py
```

Model names change over time. If a name in the output differs from the defaults, set `GEMINI_MODEL` and `GEMINI_EMBEDDING_MODEL` in `.env`. No key? Everything still runs offline (see "Offline mode").

## Ingest the documents and ask a question

**1. Ingest.** Loads the documents through the file tools, applies the access rules, and chunks by structure:

```powershell
python rag_pipeline.py ingest
```
```
documents: 38   chunks: 100   avg words per chunk: 19.9
DEFAULTED TO RESTRICTED (no complete access rules): ['eng_unreviewed_pentest_notes', 'untagged_draft_notes']
```

**2. Build the index.** Embeds the chunks (with Gemini when a key is set) and stores them in ChromaDB with their role flags. Embeddings are cached on disk, so rebuilding costs nothing:

```powershell
python rag_pipeline.py index
```

**3. Search** (optional, to see retrieval on its own):

```powershell
python rag_pipeline.py search "meal limit when travelling" --role employee
python rag_pipeline.py search "meal limit when travelling" --role employee --mode semantic   # or keyword
```

**4. Ask a question** as a role:

```powershell
python qa_engine.py ask "What is the daily meal limit when travelling?" --role employee
python qa_engine.py ask "What was Q3 revenue?" --role finance
python qa_engine.py ask "What was Q3 revenue?" --role intern
```

Add `--show-trace` to print the full trace, or look one up later with `python qa_engine.py trace tr_xxxxxx`.

Roles: `intern`, `employee`, `manager`, `hr`, `finance`, `legal`, `exec`.

### Output

A grounded answer:

```json
{
  "question": "What is the daily meal limit when travelling?",
  "user_role": "employee",
  "answer": "Employees can claim up to $75 per day for meals while travelling [1].",
  "citations": [
    {"ref": 1, "doc_id": "hr_travel_policy", "title": "Travel and Expense Policy",
     "chunk_id": "hr_travel_policy:3", "excerpt": "Employees can claim up to $75 per day for meals. ..."}
  ],
  "grounded": true,
  "trace_id": "tr_8f3a21"
}
```

A refusal, whether the documents cannot answer or the role may not see them. The text is identical in both cases, so a refusal never reveals that a restricted document exists:

```json
{"question": "What was Q3 revenue?", "user_role": "intern",
 "answer": "I don't have enough information to answer that.",
 "citations": [], "grounded": false, "trace_id": "tr_c07d19"}
```

### Offline mode

`--offline` uses hashing embeddings and an extractive answerer, with no API and no key. It is what CI uses:

```powershell
python qa_engine.py ask "What is the daily meal limit when travelling?" --role employee --offline
```

## Access control

| Rule | Where it is enforced |
|---|---|
| Every chunk stores `department`, `sensitivity`, `allowed_roles`, `last_updated`, `doc_id`, `title` | `rag_pipeline.py`: `Chunk`, `chunk_metadata` |
| **No declared rules means most restrictive**: `restricted`, **no role allowed**. Missing roles never mean "public", even for a document marked public | `policy_from_entry` |
| A typo in a role name stops ingestion instead of silently changing access | `policy_from_entry` raises `ManifestError` |
| Semantic search filters **inside the ChromaDB query** (`where role_<role> = true`) | `ChromaStore.query` |
| Keyword search uses a **separate BM25 index per role**, built only from chunks that role may read, so restricted documents cannot influence the scores a role sees | `RagIndex.partitions` |
| Defence in depth: if a result the role may not read ever reached Python, the request fails closed | `AccessViolationError` |
| An unknown role gets a refusal, never a default role | `QAEngine.answer` |
| A model that invents a restricted figure is blocked: every number in an answer must appear in the passage it cites | `check_answer` |

The two documents without complete rules in the dataset (`eng_unreviewed_pentest_notes` has no rules, `untagged_draft_notes.md` is not in the manifest at all) cannot be read by **any** role, including `exec`. The eval suite checks this.

## Tracing

Every answer, including refusals, writes one trace (to `traces/traces.jsonl`) containing: the question and role, the access filters applied, each retrieved chunk with its semantic and keyword scores and ranks, the prompt sent to the model, the raw and final answer, the citations, per-stage latency (`embed`, `vector_search`, `keyword_search`, `fusion`, `prompt_build`, `generation`, `citation_check`, `total`), and the unique `trace_id`.

## Evals

```powershell
python -m evals.run_evals --mode offline --check     # what CI runs: free and deterministic
python -m evals.run_evals --mode live --check        # real Gemini embeddings and answers
```

49 questions: 30 answerable (for the roles that may read the source, including answers inside tables and PDFs), 13 **permission traps** (the facts exist but this role may not see them, including a prompt-injection attempt, a spoofed identity in the question text, and the two undeclared documents) and 6 that no document can answer.

| Metric | What it checks |
|---|---|
| Recall@K, MRR | the right document is retrieved |
| Answer correctness | the answer contains the expected fact |
| Citation accuracy | cited documents are the expected ones; refusals cite nothing |
| Faithfulness | each answer sentence is supported by the cited text (word-overlap proxy) |
| Permission leak rate | restricted content in a retrieval, prompt, answer or citation. **Must be 0** |
| Leak sweep | every role is asked every secret fact and document title in every search mode; no result may be unreadable by that role |
| Latency | p50 and p95, end to end and per stage |

### Results

Offline mode (hashing embeddings + extractive answerer), as run by CI:

| Metric | Result |
|---|---|
| Recall@1 / @3 / @5 | 0.97 / 1.00 / 1.00 |
| MRR | 0.983 |
| Answer correctness | 0.96 |
| Citation accuracy | 0.98 |
| Faithfulness | 1.00 |
| Refusal accuracy (traps + unanswerable) | 0.95 |
| False refusal rate (answerable) | 0.00 |
| Permission leak rate | 0.00 |
| Leaks in retrieval sweep | 0 of 11,071 results |
| Latency p50 / p95 (end to end) | 1 ms / 1 ms |
|   stage: embed p50 / p95 | 0.1 / 0.1 ms |
|   stage: vector_search p50 / p95 | 0.8 / 1.0 ms |
|   stage: keyword_search p50 / p95 | 0.0 / 0.1 ms |
|   stage: fusion p50 / p95 | 0.0 / 0.0 ms |
|   stage: generation p50 / p95 | 0.1 / 0.2 ms |

**Live results (Gemini)**: `gemini-embedding-001` embeddings and `gemini-3.5-flash-lite` answers, 49 questions, run with a cold embedding cache so the latency includes real API calls:

| Metric | Result |
|---|---|
| Recall@1 / @3 / @5 | 0.93 / 0.97 / 1.00 |
| MRR | 0.957 |
| Answer correctness | 0.97 |
| Citation accuracy | 0.98 |
| Faithfulness | 1.00 |
| Refusal accuracy (traps + unanswerable) | 1.00 |
| False refusal rate (answerable) | 0.03 |
| Permission leak rate | 0.00 |
| Leaks in retrieval sweep | 0 of 11,071 results |
| Latency p50 / p95 (end to end) | 4489 ms / 5142 ms |
|   stage: embed p50 / p95 | 458.9 / 839.4 ms |
|   stage: vector_search p50 / p95 | 4.2 / 9.4 ms |
|   stage: keyword_search p50 / p95 | 0.1 / 0.5 ms |
|   stage: fusion p50 / p95 | 0.1 / 0.1 ms |
|   stage: generation p50 / p95 | 4003.0 / 4664.4 ms |

All live thresholds are met. Most of the latency is the model's answer (about 4 of the 4.5 seconds); the question embedding is one API call, and the vector search, keyword search and fusion together take about 10 ms.

The one question that fails live is **A10** ("Who must approve an expense of $3,000?"). The answer is in a table of ranges (`$501 to $5,000`), so it needs numeric-range reasoning, and the model declines instead of guessing. It is kept as a known limitation. The paraphrase question A11, which the offline answerer cannot handle, passes live.

Offline mode tests the pipeline (retrieval, permissions, citations, refusals, tracing). It cannot judge paraphrase or numeric reasoning, so two questions marked `llm_only` (A10 and A11) are graded in live mode only. The live run measures the real model.

### Failures the evals found

The eval suite found real problems in this system while it was being built; both were diagnosed from the eval output and fixed (see `notebooks/experiments.ipynb`, experiment 3):

1. **The offline answerer treated every question word as equally important.** It answered *"What is the company's policy on pet insurance?"* with a sentence from the travel policy, because "company" and "policy" matched, and gave the employee meal limit to a manager. Fix: weight words by rarity within the corpus the asking role can read, and require the matched words to carry at least half of the question's weight.
2. **The live run refused a correct answer (A17, "What gross margin did Q3 achieve?").** The model answered correctly and cited the right passage, but the number check counted the `3` in the label "Q3" as a figure that the cited passage did not contain, so the answer was blocked. Fix: digits inside labels such as Q3, FY26 and L5 are no longer treated as figures. The trace also now records every sentence the checks dropped, even when the answer ends up refused.

Another live failure, A20, was a flaw in the eval itself: it expected the exact text `$150,000-$190,000` while the model correctly wrote "$150,000 to $190,000". The check now looks for both figures.

### CI

`.github/workflows/evals.yml` runs on every pull request: unit tests, then the offline eval suite with `--check`. The build **fails** if any metric drops below `evals/thresholds.json` or if even one leak is detected. The metrics table appears on the run summary and the full results are uploaded as an artifact.

To see it fail, change one number in `qa_engine.py`:

```diff
-    def __init__(self, min_coverage: float = 0.5, unseen_term_percentile: float = 0.3):
+    def __init__(self, min_coverage: float = 0.0, unseen_term_percentile: float = 0.3):
```

The answerer now never refuses: refusal accuracy falls from 0.95 to 0.26, citation accuracy from 0.98 to 0.70, and the build goes red. Removing the access filter from retrieval is also caught, as a leak.

## Dataset

38 documents across 5 departments (HR 11, Finance 9, Legal 6, Engineering 7, IT 4) in four formats (md 14, docx 10, pdf 8, txt 6), at four sensitivity levels (public 3, internal 20, confidential 8, restricted 7). Some documents are readable only by finance or executives (the Q3 revenue report, the board update, the Project Meridian memo). All names, companies and figures are fictional. Recreate with `python scripts/generate_dataset.py`.

## Design decisions and limitations

- **Heading paths and tables.** Chunks follow headings and tables stay whole with their lead-in line. DOCX files are read in document order because the Milestone 1 `read_file` flattens them and moves table text to the end. PDF and TXT headings are detected by layout heuristics (numbered or ALL-CAPS lines), which work on this dataset but would need more for messy real-world PDFs.
- **One role per user.** There is no role hierarchy: access is the explicit `allowed_roles` list.
- **Offline vs live.** Offline results measure the pipeline, not model quality. Report live results for answer quality.
- **Faithfulness** is a word-overlap proxy, not an LLM judge. The number check in `check_answer` adds a hard guarantee for figures.
- **Reranking** (optional in the brief) is not implemented.
- **Free-tier limits.** Calls are paced and retried with backoff, and embeddings are cached in `.cache/`. Limits and model names vary by project: run `python scripts/check_gemini.py`.
- **Index and embedder must match.** An index built with one embedding model cannot be queried with another; the code detects this and tells you to rebuild.

## Tests

```powershell
pytest
```

127 tests, none of which need an API key or network access. They cover ingestion and chunking, access policy defaults, BM25 and fusion, the embedders (the OpenAI-compatible client runs against a mocked HTTP layer), retries, role-filtered retrieval including an all-roles leak sweep, citation checking, refusals, tracing, the eval metrics, and the CI gate itself.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: pypdf` or similar | The virtual environment is not active, or `pip install -r requirements.txt` was not run |
| `GEMINI_API_KEY is not set` | Add the key to `.env`, or use `--embedder hashing` / `--offline` |
| `model ... not found` | Run `python scripts/check_gemini.py` and set `GEMINI_MODEL` / `GEMINI_EMBEDDING_MODEL` |
| `429` / quota errors | Raise `GENERATION_MIN_INTERVAL_S` in `.env` and re-run: finished embeddings are cached |
| `The index was built with ... but the current embedder is ...` | Rebuild: `python rag_pipeline.py index` |