# Phase 4 — Retrieval: `Retriever`, `search` and `search_dataset`

> **Agent:** `rag-dev` (implementation may be delegated to
> `retrieval-specialist`).
> **Source of truth:** `en.subject.md` (sections VI.2 Retrieval, VI.5 Output,
> VI.6 Command-Line Interface, VI.7.1 layout, V.1/V.2/V.4 common rules) and
> `build_plan.md` (FASE 4).
> **Prerequisite:** Phase 3 is DONE as specified in `phases/phase3.md`. The
> repository currently contains the complete lexical index implementation and
> 131 passing tests (highest labelled case: 65). Re-run the Phase-3
> verification before starting if anything under `src/indexing/`,
> `src/chunking/` or `data/processed/` changed.
> **You must read before coding:** `en.subject.md` sections VI.2 (top-k
> snippets, exact `file_path`, span at most 2000 characters), VI.5 (the two
> output models), VI.6 (`uv run python -m src <command>`, configurable paths,
> degenerate inputs, tqdm) and VI.7.1 (`search_dataset` output must go under
> `data/output/search_results/<Scope>/`).

---

## 1. Objective

Turn the persisted lexical index of Phase 3 into the retrieval layer that every
later phase uses: a pure, in-memory `Retriever` that maps a question to ranked
`MinimalSource` records, plus the `search` and `search_dataset` commands of the
Fire CLI.

The hard contract of this phase:

1. `uv run python -m src search "<query>" --k 10` prints ranked source
   locations, one per line:
   `data/raw/vllm-0.10.1/... [first:last]`.
2. `uv run python -m src search_dataset ...` reads a `RagDataset`, searches
   every question, and writes a `StudentSearchResults` JSON whose
   `search_results` preserve the input order and whose `k` is the requested
   `k`.
3. Every returned `file_path` is the exact string stored by the Phase-3
   indexer (`data/raw/vllm-0.10.1/...`) and is never normalised, shortened or
   re-rooted at retrieval time.
4. Every returned span is the exact chunk span stored in the index; the
   retriever performs no slicing, merging or re-chunking. The Phase-2/Phase-3
   invariant already guarantees at most `max_chunk_size` characters.
5. Degenerate inputs never produce a traceback: empty query, punctuation-only
   query, query without known terms, `k=0`, negative `k`, missing index,
   missing dataset, malformed JSON, empty dataset and unwritable output.

At the end of this phase you must be able to:

- Load `data/processed/` once and answer many questions in the same process.
- Explain why retrieval only reads index metadata and never reads corpus files.
- Demonstrate that the produced JSON validates against `StudentSearchResults`
  and is accepted by the moulinette.
- Pass `pytest`, `flake8` and `mypy --strict` with zero errors.

**Non-goals for this phase:** do not implement `evaluate` (Phase 5), recall
(IoU / tuning), answer generation (Phase 7), semantic embeddings, hybrid
retrieval, caching, incremental indexing or the HTTP API. Do not import or call
the moulinette from Python.

---

## 2. Files to create and modify

```
src/
├── config.py                     # MODIFY: add DEFAULT_K only
├── cli.py                        # MODIFY: add search + search_dataset
└── retrieval/
    ├── __init__.py               # NEW: re-exports
    └── retriever.py              # NEW: Retriever + run_dataset_search
tests/
├── conftest.py                   # MODIFY: tiny_index / tiny_retriever fixtures
├── test_retriever.py             # NEW
├── test_dataset_search.py        # NEW
└── test_cli_retrieval.py         # NEW
```

Do NOT touch `src/chunking/**`, `src/indexing/**`, `src/models.py`,
`src/io_utils.py`, `pyproject.toml`, `Makefile` or `README.md`. No new runtime
dependencies: this phase uses only the standard library, `pydantic`, `numpy`
(transitively through the index), `tqdm` and `fire`, all already installed.

The implementation is deliberately small: the heavy work stays in
`BM25Index.search`; this phase is a thin, well-validated adapter plus batch
orchestration and the CLI boundary.

---

## 3. Cross-phase invariants the retriever must preserve

### 3.1 Paths are verbatim

`IndexedChunk.file_path` was produced by the Phase-3 indexer rooted at the
project root, e.g. `data/raw/vllm-0.10.1/docs/features/lora.md`. The moulinette
compares paths verbatim, so:

- the retriever copies `record.file_path` byte-for-byte;
- it never calls `Path.resolve()`, `Path.relative_to()`, `to_posix_path()` or
  any re-rooting helper on it;
- it never reconstructs a path from the chunk id or from a corpus prefix.

### 3.2 Spans are copied, never recomputed

For document `doc_id`, the returned `MinimalSource` must satisfy:

```
first_character_index == chunks[doc_id].first_character_index
last_character_index  == chunks[doc_id].last_character_index
```

The `end` index stays **exclusive**, exactly as in Phases 2–3. The retriever
does not open the file and does not verify `text[first:last]`: that is already
guaranteed by `validate_chunks` before persistence, and Phase 7 is responsible
for reading the span text when building the prompt.

### 3.3 No source deduplication or merging

`BM25Index.search` already returns unique doc ids, best score first, ties by
ascending doc id. Two different chunks of the same file may legitimately appear
in the top-k; both are valid retrieval results for recall@k. Do not:

- deduplicate by `file_path` (this would throw away useful candidate spans);
- merge overlapping spans (this could exceed 2000 characters and break the
  moulinette contract);
- re-rank or filter by score threshold (Phase 6 tunes retrieval, not Phase 4).

### 3.4 Exactly one index load per command

`search` and `search_dataset` load the index exactly once, build one
`Retriever`, then loop. Never call `load_index` inside `Retriever.search`.
This is what satisfies the throughput requirement (90 s for 200 questions).

---

## 4. `src/config.py` — additive change

Add one constant and export it; do not change `IndexConfig`:

```python
DEFAULT_K: int = 10
```

Add `"DEFAULT_K"` to `__all__` in alphabetical order. Rationale: the CLI must
not repeat the literal `10`; `--k` remains configurable and a caller may omit
it, matching the subject examples where `--k` is always passed explicitly.

---

## 5. `src/retrieval/retriever.py` — exact interface

### 5.1 Module docstring and imports

```python
"""Top-k retrieval over a persisted lexical index."""
from typing import List, Sequence, Tuple

from tqdm import tqdm

from src.indexing.bm25 import BM25Index
from src.models import (
    IndexedChunk,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
```

Use `typing.List`/`Sequence`/`Tuple` explicitly, consistent with Phases 1–3.
`AnsweredQuestion` is not imported: `RagDataset.rag_questions` already exposes
the common `question_id` and `question` fields through the union, and unused
imports fail `flake8`/`mypy --strict`.

### 5.2 `Retriever`

```python
class Retriever:
    """Map BM25 document ids to ranked MinimalSource records."""

    def __init__(
        self,
        index: BM25Index,
        chunks: Sequence[IndexedChunk],
    ) -> None:
        """Bind a built index to the chunk records it scores.

        Args:
            index: A built BM25 index.
            chunks: One record per document id, in doc id order.

        Raises:
            ValueError: If the index is not built or the number of chunk
                records differs from ``index.doc_count``.
        """

    @property
    def doc_count(self) -> int:
        """Number of documents available for retrieval."""

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Return up to k source locations ranked for ``query``.

        Args:
            query: Natural-language question or identifier.
            k: Maximum number of sources; ``k <= 0`` returns ``[]``.

        Returns:
            Sources ordered exactly like ``BM25Index.search``: descending
            score, ties by ascending document id. Only documents with a
            strictly positive BM25 score are returned.
        """
```

Constructor requirements (normative):

1. `if not index.is_built: raise ValueError("cannot retrieve from an index
   that has not been built")`.
2. `if len(chunks) != index.doc_count: raise ValueError(...)`; the message
   must include both counts. This mirrors `save_index`'s invariant and turns a
   corrupt metadata file into a clean CLI error instead of an `IndexError`.
3. Store the index and `self._chunks: Tuple[IndexedChunk, ...] =
   tuple(chunks)`. Copying to a tuple makes the retriever immutable with
   respect to later mutations of the caller's list and is cheap (45,227
   references).
4. `doc_count` returns `self._index.doc_count` (not `len(chunks)`, though both
   are equal after validation).

`search` algorithm (normative, keep it this small):

```python
if k <= 0:
    return []
hits = self._index.search(query, k)
sources: List[MinimalSource] = []
for hit in hits:
    record = self._chunks[hit.doc_id]
    sources.append(
        MinimalSource(
            file_path=record.file_path,
            first_character_index=record.first_character_index,
            last_character_index=record.last_character_index,
        )
    )
return sources
```

Why a new `MinimalSource` instead of returning the `IndexedChunk` directly:
`IndexedChunk` is a subclass carrying the extra `kind` field; the public
retrieval contract is the three-field `MinimalSource` from the subject, and
constructing it here keeps the output model stable if `IndexedChunk` evolves.

### 5.3 Search semantics table

| Input | Required result |
|---|---|
| `k <= 0` | `[]`, no exception |
| empty query `""` | `[]` (tokenizer yields no tokens) |
| whitespace-only query | `[]` |
| punctuation-only query | `[]` |
| unknown identifier | `[]` |
| query matching more than `k` docs | exactly `k` sources |
| query matching fewer than `k` docs | only positive-score matches |
| no index built | `ValueError` from the constructor, before searching |
| chunk count mismatch | `ValueError` from the constructor |

The retriever is synchronous, read-only after construction and safe to reuse
for every question of a dataset.

### 5.4 Batch helper `run_dataset_search`

Keep the JSON-producing loop out of the CLI so it can be unit-tested without
Fire and reused later by `answer_dataset` (Phase 7 needs the same traversal
pattern).

```python
def run_dataset_search(
    dataset: RagDataset,
    retriever: Retriever,
    k: int,
    show_progress: bool = True,
) -> StudentSearchResults:
    """Search every question of a dataset and build the output model.

    Args:
        dataset: Validated questions, answered or unanswered.
        retriever: Retriever loaded once for the whole run.
        k: Number of sources per question; must be >= 0.
        show_progress: Whether to display the ``Searching`` tqdm bar.

    Returns:
        One ``MinimalSearchResults`` per input question, in input order,
        with the requested ``k`` recorded.

    Raises:
        ValueError: If ``k`` is negative.
    """
```

Algorithm:

1. `if k < 0: raise ValueError(f"k must be >= 0, got {k}")`. This is required
   because `StudentSearchResults.k` has `ge=0`; a clean explicit message is
   better than a pydantic error at the end of a long run.
2. Create one tqdm bar:
   `bar = tqdm(total=len(dataset.rag_questions), desc="Searching",
   unit="question", disable=not show_progress)`.
3. For each `question` in `dataset.rag_questions`, in order:
   - `sources = retriever.search(question.question, k)`;
   - append `MinimalSearchResults(question_id=question.question_id,
     question=question.question, retrieved_sources=sources)`;
   - `bar.update(1)`.
4. `bar.close()` in a `finally` block (or use the `tqdm` context manager), so a
   programming error cannot leave a dangling bar.
5. Return `StudentSearchResults(search_results=results, k=k)`.

Do not skip empty questions, do not deduplicate question ids, do not reorder
the dataset and do not inspect `sources`/`answer` on answered questions.

### 5.5 Complexity

The cost is dominated by `BM25Index.search` (a dense score vector over the
document count plus the postings visited by the query terms); the retriever adds
only `O(k)` record copying and performs zero corpus file I/O. On the Phase-3
corpus, retrieval was measured at ~0.02 s/query, so 200 questions are projected
at a few seconds, far below the 90-second limit. Report the measured number, not
this estimate.

---

## 6. `src/retrieval/__init__.py` — re-exports

```python
"""Retrieval over the lexical index."""
from src.retrieval.retriever import Retriever, run_dataset_search

__all__ = ["Retriever", "run_dataset_search"]
```

Importing `src.retrieval` must be side-effect free (no index load, no tqdm).

---

## 7. `src/cli.py` — new commands (exact interface)

Add `DEFAULT_K` to the existing `from src.config import (...)` block (do not
duplicate `DEFAULT_PROCESSED_PATH`, which Phase 3 already imports), then add
these imports:

```python
from pathlib import Path

from src.indexing.storage import load_index
from src.io_utils import load_rag_dataset, save_model, to_posix_path
from src.retrieval.retriever import Retriever, run_dataset_search
```

Add a small private helper:

```python
def _load_retriever(index_directory: str) -> Retriever:
    """Load the persisted index and wrap it in a Retriever.

    Args:
        index_directory: Directory holding ``index.npz`` and
            ``index_meta.json``.

    Returns:
        A retriever ready for any number of ``search`` calls.

    Raises:
        ValueError: If the index is missing, corrupt or inconsistent.
    """
    index, chunks, _ = load_index(index_directory)
    return Retriever(index, chunks)
```

No `try/except` inside this helper: the commands own the single boundary
handler, exactly like `index`.

### 7.1 `Rag.search`

```python
def search(
    self,
    query: str,
    k: int = DEFAULT_K,
    index_directory: str = DEFAULT_PROCESSED_PATH,
) -> None:
    """Print the top-k source locations for one query.

    Args:
        query: Question or identifier to search.
        k: Maximum number of sources; ``k=0`` prints nothing.
        index_directory: Directory holding the persisted index.

    Raises:
        SystemExit: Status 1 after printing ``error: ...`` to stderr when
            ``k`` is negative or the index cannot be loaded.
    """
```

Body contract:

```python
try:
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    retriever = _load_retriever(index_directory)
except ValueError as exc:
    print(f"error: {exc}", file=sys.stderr)
    raise SystemExit(1) from None
for source in retriever.search(query, k):
    print(
        f"{source.file_path} "
        f"[{source.first_character_index}:"
        f"{source.last_character_index}]"
    )
```

- No header, no score, no extra line: one line per source, exactly the format
  of the subject example (`path [first:last]`).
- No matches, empty query or `k=0` produce no output and exit status 0.
- The index is loaded once; `query` may be any string.

### 7.2 `Rag.search_dataset`

Required parameters first, then defaults (Python syntax and Fire flags both
work):

```python
def search_dataset(
    self,
    dataset_path: str,
    save_directory: str,
    k: int = DEFAULT_K,
    index_directory: str = DEFAULT_PROCESSED_PATH,
) -> None:
    """Search a whole dataset and write a StudentSearchResults JSON file.

    Args:
        dataset_path: Input RagDataset JSON, answered or unanswered.
        save_directory: Output directory; created recursively if missing.
        k: Sources requested per question; must be >= 0.
        index_directory: Directory holding the persisted index.

    Raises:
        SystemExit: Status 1 after printing ``error: ...`` to stderr for an
            invalid ``k``, a missing/malformed dataset, a missing/corrupt
            index, or an unwritable destination.
    """
```

Body contract:

```python
destination = Path(save_directory) / Path(dataset_path).name
try:
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    dataset = load_rag_dataset(dataset_path)
    retriever = _load_retriever(index_directory)
    results = run_dataset_search(dataset, retriever, k)
    save_model(results, destination)
except ValueError as exc:
    print(f"error: {exc}", file=sys.stderr)
    raise SystemExit(1) from None
print(
    "Saved student_search_results to "
    f"{to_posix_path(destination)}"
)
```

Normative details:

1. **Output filename** is the dataset basename: `dataset_docs_public.json`
   stays `dataset_docs_public.json`. The caller scopes `--save_directory`
   (`.../UnansweredQuestions` vs `.../AnsweredQuestions`); the command never
   invents a scope or a timestamp.
2. `save_model` (Phase 1) creates parent directories and serialises with
   `model_dump_json(indent=2)`. Do not reimplement JSON writing in `cli.py`.
3. `load_rag_dataset` accepts both `AnsweredQuestion` and `UnansweredQuestion`
   entries; extra fields (`difficulty`, `is_valid`, `sources`, `answer`) are
   ignored by the models.
4. `save_directory` is required: this avoids accidentally writing official
   results into an unscoped folder, which would overwrite results when the
   public docs/code datasets share filenames.
5. `destination` is a pure path expression, so compute it before the `try`
   block. This keeps the success `print` type-safe under `mypy --strict` (it
   is never possibly-unbound) without attempting any filesystem write before
   the dataset and index have been validated.
6. Only `ValueError` is caught. Genuine bugs keep their traceback during
   development.
7. Do not import `moulinette` and do not compute recall here.

Fire invocation examples that must work:

```bash
uv run python -m src search "How to configure OpenAI server?" --k 10
uv run python -m src search "skip_sampler_cpu_output" --k 5 \
  --index_directory data/processed
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

---

## 8. Tests (write them, they must pass)

Existing suite: 131 tests. Highest labelled case: 65. Continue numbering at
**66**. All tests follow the Phase-1/2/3 style: typed parameters, PEP 257
English docstrings, flake8 max line 79, no prints, `tmp_path`/`monkeypatch` for
files, no network, no model download, no real-corpus dependency in unit tests.

### 8.1 `tests/conftest.py` — new fixtures

Add two fixtures that reuse the existing `tiny_project`:

```python
@pytest.fixture
def tiny_index(
    tiny_project: Path,
) -> Tuple[BM25Index, List[IndexedChunk]]:
    """Build the tiny corpus index once and return it with its records."""

@pytest.fixture
def tiny_retriever(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> Retriever:
    """Wrap the tiny index in a Retriever."""
```

Both call `index_corpus(IndexConfig(), show_progress=False)` and then
`load_index("data/processed")`. The `tiny_project` fixture already changes the
working directory, so every recorded path starts with `data/raw/tiny/`.

### 8.2 `tests/test_retriever.py` — cases 66–84

Use a deterministic three-document helper built directly with `BM25Index`
(mirroring `tests/test_storage.py`) so the expected ranking does not depend on
the chunker:

- doc 0: `openai server configuration` in the body, record path
  `data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md`, span
  `[0:120)`, kind `markdown`;
- doc 1: `lora adapters serving` in the body, record path
  `data/raw/vllm-0.10.1/docs/features/lora.md`, span `[0:200)`, kind
  `markdown`;
- doc 2: `sampler skip output` in the body, record path
  `data/raw/vllm-0.10.1/vllm/model_executor/layers/sampler.py`, span
  `[0:80)`, kind `python`.

| Case | Assertion |
|---|---|
| 66 | `Retriever(unbuilt_index, [])` raises `ValueError` |
| 67 | a chunk list shorter than `doc_count` raises `ValueError` naming both counts |
| 68 | a chunk list longer than `doc_count` raises `ValueError` naming both counts |
| 69 | a valid retriever reports `doc_count == 3` |
| 70 | `search("openai server", 3)` returns at most `k` sources |
| 71 | the top source of `search("openai server", 3)` is the OpenAI file |
| 72 | returned `file_path`, `first_character_index`, `last_character_index` equal the corresponding record exactly |
| 73 | returned objects are plain `MinimalSource`, not `IndexedChunk` (no `kind` survives) |
| 74 | order matches `index.search(...)` doc ids one-to-one |
| 75 | `k=1` returns exactly one source |
| 76 | `k=0` returns `[]` |
| 77 | `k=-5` returns `[]` |
| 78 | `search("", 5)` returns `[]` |
| 79 | `search(" \t\n!!! ???", 5)` returns `[]` |
| 80 | `search("zzz_unknown_identifier", 5)` returns `[]` |
| 81 | `k=99` returns only documents with a positive BM25 score (not all three) |
| 82 | repeated identical calls return equal lists |
| 83 | mutating the caller's chunk list after construction does not change the retriever |
| 84 | records with nonexistent paths still search successfully (proves no file I/O) |

### 8.3 `tests/test_dataset_search.py` — cases 85–95

Build the dataset directly with pydantic, never through Fire:

| Case | Assertion |
|---|---|
| 85 | one `MinimalSearchResults` per question, same order, same `question_id` and `question` |
| 86 | output `k` equals the requested `k`; each `retrieved_sources` has at most `k` entries |
| 87 | sources for each question equal `retriever.search(question, k)` |
| 88 | `k=0` yields one entry per question with `retrieved_sources == []` and `k == 0` |
| 89 | `k=-1` raises `ValueError` before building any result |
| 90 | an empty `RagDataset(rag_questions=[])` yields empty `search_results` and the requested `k` |
| 91 | `AnsweredQuestion` entries (with `sources`/`answer` extras) are accepted |
| 92 | a question whose text is empty produces one entry with empty sources |
| 93 | duplicate `question_id` values are preserved as separate entries |
| 94 | the result round-trips through `model_dump_json` / `model_validate_json` |
| 95 | two runs with the same inputs produce equal models |

Call `run_dataset_search(..., show_progress=False)` in unit tests to keep the
output clean.

### 8.4 `tests/test_cli_retrieval.py` — cases 96–120

All CLI tests use `tiny_project` and build the index first with
`index_corpus(IndexConfig(), show_progress=False)`. Capture output with
`capsys` and call Fire exactly as a user would.

| Case | Assertion |
|---|---|
| 96 | `search "quixotic" --k 3` prints one line per source in `path [first:last]` format |
| 97 | `search ... --k 1` prints exactly one source line |
| 98 | `search ... --k 0` prints nothing and exits successfully |
| 99 | `search "   " --k 5` prints nothing, no traceback |
| 100 | missing index -> `SystemExit(1)`, stderr starts with `error:`, no traceback |
| 101 | `--index_directory out/idx` reads a custom index built at `out/idx` |
| 102 | `search_dataset` writes `<save_directory>/<dataset basename>.json` |
| 103 | the output file parses and validates as `StudentSearchResults` |
| 104 | output `k` equals `--k` and `len(search_results)` equals the dataset length |
| 105 | every output path starts with `data/raw/tiny/`; every span width is `<= 2000` |
| 106 | a missing nested `--save_directory` is created recursively |
| 107 | missing dataset -> `SystemExit(1)`, clean `error:`, no output file |
| 108 | malformed JSON -> `SystemExit(1)`, clean `error:` |
| 109 | empty dataset (`rag_questions: []`) writes a valid file with empty results |
| 110 | `search_dataset --k 0` writes empty `retrieved_sources` for every question |
| 111 | `search_dataset --k=-1` -> `SystemExit(1)`, clean `error:` |
| 112 | an AnsweredQuestions dataset is accepted |
| 113 | success output contains `Saved student_search_results to` and the destination |
| 114 | duplicate question ids appear twice in the output |
| 115 | running `search_dataset` twice produces byte-identical JSON |
| 116 | `Rag.search` has a non-empty docstring (Fire help surface) |
| 117 | `Rag.search_dataset` has a non-empty docstring |
| 118 | dataset root of the wrong type (`[]`) -> clean exit 1 |
| 119 | dataset question missing the `question` field -> clean exit 1 |
| 120 | `search_dataset` with a missing index -> clean exit 1 and no output file |

For case 99 use a whitespace-only positional argument rather than a bare `""`,
because Fire's empty-string handling is version-dependent; whitespace exercises
the same tokenizer path without depending on Fire internals.

### 8.5 Test-quality rules

- Never assert on BM25 absolute scores: they are implementation details and
  Phase 6 may tune `k1`/`b`. Assert order and file/span identity instead.
- Never rely on tqdm output text; assert only exit status, stderr error prefix,
  stdout lines and JSON content.
- Close every opened file with a context manager.
- Keep every test independent; the `tiny_project` fixture gives each test its
  own temporary project root.

---

## 9. Implementation order (do it in this order)

1. `src/config.py`: add `DEFAULT_K` and update `__all__`.
2. `src/retrieval/retriever.py`: `Retriever` only.
3. `src/retrieval/__init__.py`: re-export the class.
4. `tests/test_retriever.py` + the two conftest fixtures; run cases 66–84.
5. `run_dataset_search` in `retriever.py`; write `tests/test_dataset_search.py`;
   run cases 85–95.
6. `src/cli.py`: add `_load_retriever`, `search`, `search_dataset`; run cases
   96–120.
7. Run the full suite and both lint targets; fix strict typing before the
   real-corpus run.
8. Build/reload the real index and run both dataset searches, timed.
9. Validate the JSON shapes and run the moulinette for format + baseline.
10. Report back using section 12.

---

## 10. Verification (all commands must exit 0 unless stated)

### 10.1 Unit tests and lint

```bash
uv run pytest tests/ -v
make lint
make lint-strict
```

Expected: 186+ tests pass (131 existing + 55 new); both lint targets exit 0
with no new ignores or `# type: ignore` comments.

### 10.2 Real index and single-query smoke test

```bash
time uv run python -m src index --max_chunk_size 2000
time uv run python -m src search "How to configure OpenAI server?" --k 10
time uv run python -m src search "skip_sampler_cpu_output" --k 5
uv run python -m src search "How to serve multiple LoRA adapters?" --k 10
```

Expected:

- indexing stays well under the 300 s hard limit (Phase 3 measured ~10 s);
- each search prints at most 10 lines;
- every path starts with `data/raw/vllm-0.10.1/`;
- every `last - first` is `<= 2000`;
- the expected top files are plausible: `docs/serving/openai_compatible_server.md`,
  `vllm/model_executor/layers/sampler.py`, `docs/features/lora.md`;
- `search ... --k 0` prints nothing and exits 0.

### 10.3 Dataset runs (199 questions, hard limit 90 s for 200)

```bash
time uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

time uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Expected files:

```
data/output/search_results/UnansweredQuestions/dataset_docs_public.json
data/output/search_results/UnansweredQuestions/dataset_code_public.json
```

Expected contents:

- docs: 100 entries; code: 99 entries;
- `k == 10` in both files;
- each `retrieved_sources` has at most 10 entries;
- every `file_path` starts with `data/raw/vllm-0.10.1/`;
- every `0 <= first < last` and `last - first <= 2000`;
- each file validates against `StudentSearchResults`.

Validate explicitly:

```bash
uv run python - <<'PY'
import json
from pathlib import Path

from src.models import StudentSearchResults

base = Path("data/output/search_results/UnansweredQuestions")
expected = {
    "dataset_docs_public.json": 100,
    "dataset_code_public.json": 99,
}
for name, count in expected.items():
    data = json.loads((base / name).read_text(encoding="utf-8"))
    model = StudentSearchResults.model_validate(data)
    assert model.k == 10
    assert len(model.search_results) == count
    for result in model.search_results:
        assert len(result.retrieved_sources) <= 10
        for source in result.retrieved_sources:
            assert source.file_path.startswith("data/raw/vllm-0.10.1/")
            width = (
                source.last_character_index
                - source.first_character_index
            )
            assert 0 < width <= 2000
    print(name, "OK", len(model.search_results))
PY
```

### 10.4 Official format check (baseline only)

The recall thresholds are Phase 5/6; here only confirm that the moulinette
accepts the output and record the baseline:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000

./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000
```

Required in this phase: `Student data is valid: True` for both. Record the
reported recall@1/3/5/10 as the Phase-5 baseline; do not tune anything yet.

### 10.5 Degenerate-input spot checks

```bash
uv run python -m src search "" --k 5
uv run python -m src search "   " --k 0
uv run python -m src search "no_such_identifier_zzz" --k 5
uv run python -m src search "anything" --k=-1
uv run python -m src search_dataset --dataset_path /nope.json \
  --save_directory /tmp/out
uv run python -m src search --index_directory /nope --k 5
```

Expected: empty output where appropriate; otherwise `error: ...` on stderr and
exit status 1; never a traceback, and never a partially written JSON for a
failed `search_dataset`.

---

## 11. Definition of Done (check every box before reporting back)

- [ ] `src/config.py` exports `DEFAULT_K = 10`; no literal `10` for `k` appears
      in `cli.py`.
- [ ] `Retriever` validates built index and chunk/doc count, copies chunk
      references into an immutable tuple and never reads corpus files.
- [ ] `Retriever.search` returns `MinimalSource` objects whose paths and spans
      are copied verbatim, preserves BM25 order, and returns `[]` for
      `k <= 0`, empty/whitespace/punctuation queries and unknown terms.
- [ ] No deduplication by file, no span merging, no score threshold.
- [ ] `run_dataset_search` preserves dataset order, ids and questions, records
      the requested `k`, shows a `Searching` tqdm bar, handles empty datasets
      and rejects negative `k`.
- [ ] `search` prints exactly `file_path [first:last]` lines and nothing else.
- [ ] `search_dataset` writes `<save_directory>/<dataset basename>.json` via
      `save_model`, creating parents, and prints
      `Saved student_search_results to <path>`.
- [ ] Both commands load the index exactly once per invocation and accept
      `--index_directory`; all other paths are configurable CLI arguments.
- [ ] Every malformed/missing input path produces `error:` on stderr and exit
      status 1 with no traceback; `k=0` never crashes.
- [ ] Output JSON validates against `StudentSearchResults`; docs output has
      100 entries and code output has 99; every span is `<= 2000` characters.
- [ ] Both moulinette runs report `Student data is valid: True` (recall may
      still be below threshold; that is Phase 5/6 work).
- [ ] Two dataset runs complete for all 199 public questions well under 90 s.
- [ ] All 55 new tests pass and all 131 previous tests remain green; `make
      lint` and `make lint-strict` exit 0.
- [ ] Every public class/function has a PEP 257 English docstring; zero inline
      comments; no new mypy ignores.
- [ ] No Phase-5+ code exists (no `evaluate`, recall, generation, embeddings,
      hybrid, cache or API).

---

## 12. Reporting back

When done, reply with:

1. Files created and modified, with line counts.
2. The 55 new test names (one line each, numbered 66–120).
3. Verification numbers:
   - pytest summary line;
   - `make lint` and `make lint-strict` exit codes;
   - real `index` wall time and chunk count;
   - wall time for the docs dataset, the code dataset and the sum (199
     questions);
   - entry counts, `k` and validation result for both output files;
   - top-3 hits of the three smoke queries.
4. The moulinette output for both datasets (`Student data is valid` plus the
   recall table) as the Phase-5 baseline.
5. Design decisions you made beyond this spec (if any) and why.
6. Any assumption you had to make.
7. Confirmation that every command in section 10 exited with the expected
   status.

Do not start Phase 5 (`recall.py`, `evaluate`, tuning) until this phase is
reviewed and validated.
