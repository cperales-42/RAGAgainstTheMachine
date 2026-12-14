"""Tests for top-k retrieval in src.retrieval.retriever."""
from typing import List, Tuple

import pytest

from src.config import IndexConfig
from src.indexing.bm25 import BM25Index
from src.models import IndexedChunk, MinimalSource
from src.retrieval import Retriever

_OPENAI_PATH = (
    "data/raw/vllm-0.10.1/docs/serving/"
    "openai_compatible_server.md"
)
_LORA_PATH = "data/raw/vllm-0.10.1/docs/features/lora.md"
_SAMPLER_PATH = (
    "data/raw/vllm-0.10.1/vllm/model_executor/layers/sampler.py"
)


def _sample_index() -> BM25Index:
    """Build a deterministic three-document BM25 index.

    Returns:
        A built index with the three sample documents.
    """
    config = IndexConfig()
    index = BM25Index(
        k1=config.k1,
        b=config.b,
        weight_body=config.weight_body,
        weight_header=config.weight_header,
        weight_path=config.weight_path,
    )
    index.add_document(
        0,
        {
            "body": ["openai", "server", "configuration"],
            "header": ["openai", "compatible", "server"],
            "path": ["docs", "serving", "openai", "compatible", "server"],
        },
    )
    index.add_document(
        1,
        {
            "body": ["lora", "adapters", "serving"],
            "header": ["lora"],
            "path": ["docs", "features", "lora"],
        },
    )
    index.add_document(
        2,
        {
            "body": ["sampler", "skip", "output"],
            "header": ["sampler"],
            "path": ["vllm", "model_executor", "layers", "sampler"],
        },
    )
    index.build()
    return index


def _sample_chunks() -> List[IndexedChunk]:
    """Return the three chunk records matching the sample index.

    Returns:
        One record per sample document, in doc id order.
    """
    return [
        IndexedChunk(
            file_path=_OPENAI_PATH,
            first_character_index=0,
            last_character_index=120,
            kind="markdown",
        ),
        IndexedChunk(
            file_path=_LORA_PATH,
            first_character_index=0,
            last_character_index=200,
            kind="markdown",
        ),
        IndexedChunk(
            file_path=_SAMPLER_PATH,
            first_character_index=0,
            last_character_index=80,
            kind="python",
        ),
    ]


def _sample_retriever() -> Tuple[Retriever, BM25Index]:
    """Build the sample index and wrap it in a retriever.

    Returns:
        The retriever and the index it uses.
    """
    index = _sample_index()
    return Retriever(index, _sample_chunks()), index


def test_case66_rejects_unbuilt_index() -> None:
    """Case 66: constructing from an unbuilt index raises ValueError."""
    with pytest.raises(ValueError, match="not been built"):
        Retriever(BM25Index(), [])


def test_case67_rejects_short_chunk_list() -> None:
    """Case 67: fewer records than documents raises ValueError."""
    index = _sample_index()
    with pytest.raises(ValueError, match="2 chunk records for 3 documents"):
        Retriever(index, _sample_chunks()[:2])


def test_case68_rejects_long_chunk_list() -> None:
    """Case 68: more records than documents raises ValueError."""
    index = _sample_index()
    chunks = _sample_chunks()
    chunks.append(
        IndexedChunk(
            file_path="data/raw/vllm-0.10.1/extra.py",
            first_character_index=0,
            last_character_index=10,
            kind="python",
        )
    )
    with pytest.raises(ValueError, match="4 chunk records for 3 documents"):
        Retriever(index, chunks)


def test_case69_reports_doc_count() -> None:
    """Case 69: a valid retriever exposes the index document count."""
    retriever, _ = _sample_retriever()
    assert retriever.doc_count == 3


def test_case70_returns_at_most_k_sources() -> None:
    """Case 70: the result never exceeds the requested k."""
    retriever, _ = _sample_retriever()
    assert len(retriever.search("openai server", 3)) <= 3


def test_case71_top_hit_is_expected_file() -> None:
    """Case 71: the best hit maps to the OpenAI document."""
    retriever, _ = _sample_retriever()
    sources = retriever.search("openai server", 3)
    assert sources
    assert sources[0].file_path == _OPENAI_PATH


def test_case72_copies_file_path_and_span() -> None:
    """Case 72: path and offsets are copied from the chunk record."""
    retriever, index = _sample_retriever()
    top = index.search("openai server", 1)[0]
    record = _sample_chunks()[top.doc_id]
    source = retriever.search("openai server", 1)[0]
    assert source.file_path == record.file_path
    assert source.first_character_index == record.first_character_index
    assert source.last_character_index == record.last_character_index


def test_case73_returns_plain_minimal_sources() -> None:
    """Case 73: results are MinimalSource, not IndexedChunk."""
    retriever, _ = _sample_retriever()
    sources = retriever.search("openai server", 3)
    assert all(type(source) is MinimalSource for source in sources)


def test_case74_preserves_bm25_order() -> None:
    """Case 74: source order matches the underlying BM25 ranking."""
    retriever, index = _sample_retriever()
    hits = index.search("serving", 3)
    sources = retriever.search("serving", 3)
    expected = [_sample_chunks()[hit.doc_id].file_path for hit in hits]
    assert [source.file_path for source in sources] == expected


def test_case75_k_one_returns_one_source() -> None:
    """Case 75: k=1 returns exactly one source."""
    retriever, _ = _sample_retriever()
    assert len(retriever.search("openai server", 1)) == 1


def test_case76_k_zero_returns_empty() -> None:
    """Case 76: k=0 returns an empty list."""
    retriever, _ = _sample_retriever()
    assert retriever.search("openai server", 0) == []


def test_case77_negative_k_returns_empty() -> None:
    """Case 77: a negative k returns an empty list."""
    retriever, _ = _sample_retriever()
    assert retriever.search("openai server", -5) == []


def test_case78_empty_query_returns_empty() -> None:
    """Case 78: an empty query returns no sources."""
    retriever, _ = _sample_retriever()
    assert retriever.search("", 5) == []


def test_case79_punctuation_query_returns_empty() -> None:
    """Case 79: whitespace and punctuation tokenize to nothing."""
    retriever, _ = _sample_retriever()
    assert retriever.search(" \t\n!!! ???", 5) == []


def test_case80_unknown_terms_return_empty() -> None:
    """Case 80: terms absent from the index return no sources."""
    retriever, _ = _sample_retriever()
    assert retriever.search("zzz_unknown_identifier", 5) == []


def test_case81_large_k_returns_only_positive_scores() -> None:
    """Case 81: a large k does not return zero-score documents."""
    retriever, _ = _sample_retriever()
    sources = retriever.search("openai server", 99)
    assert [source.file_path for source in sources] == [_OPENAI_PATH]


def test_case82_repeated_calls_are_deterministic() -> None:
    """Case 82: identical calls return equal results."""
    retriever, _ = _sample_retriever()
    first = retriever.search("openai server", 3)
    second = retriever.search("openai server", 3)
    assert first == second


def test_case83_copies_chunk_sequence() -> None:
    """Case 83: mutating the caller's list does not affect the retriever."""
    index = _sample_index()
    chunks = _sample_chunks()
    retriever = Retriever(index, chunks)
    before = retriever.search("openai server", 3)
    chunks.append(
        IndexedChunk(
            file_path="data/raw/vllm-0.10.1/extra.py",
            first_character_index=0,
            last_character_index=10,
            kind="python",
        )
    )
    assert retriever.doc_count == 3
    assert retriever.search("openai server", 3) == before


def test_case84_does_not_read_corpus_files() -> None:
    """Case 84: retrieval works with paths that do not exist on disk."""
    index = _sample_index()
    chunks = [
        record.model_copy(
            update={"file_path": f"/definitely/not/here/{i}.py"}
        )
        for i, record in enumerate(_sample_chunks())
    ]
    retriever = Retriever(index, chunks)
    sources = retriever.search("openai server", 3)
    assert sources
    assert sources[0].file_path == "/definitely/not/here/0.py"
