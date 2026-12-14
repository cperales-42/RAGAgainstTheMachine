"""Shared pytest fixtures for the RAG test suite."""
from pathlib import Path
from typing import List, Tuple

import pytest

from src.config import IndexConfig
from src.indexing import BM25Index, index_corpus, load_index
from src.models import IndexedChunk
from src.retrieval import Retriever


@pytest.fixture
def tiny_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a three-file corpus under data/raw/tiny and chdir to its root.

    Args:
        tmp_path: Pytest per-test temporary directory.
        monkeypatch: Pytest monkeypatch helper for chdir.

    Returns:
        The project root holding ``data/raw/tiny``.
    """
    root = tmp_path / "project"
    corpus = root / "data" / "raw" / "tiny"
    corpus.mkdir(parents=True)
    (corpus / "alpha.py").write_text(
        '"""Alpha module."""\n\n\n'
        "def quixotic_tokenizer_v2(text: str) -> str:\n"
        '    """Return the text with a marker appended."""\n'
        '    return text + "!"\n',
        encoding="utf-8",
    )
    (corpus / "beta.py").write_text(
        '"""Beta module."""\n\n\n'
        "def mundane_helper(n: int) -> int:\n"
        '    """Return n plus one."""\n'
        "    return n + 1\n",
        encoding="utf-8",
    )
    (corpus / "guide.md").write_text(
        "# Frosting Guide\n\n"
        "A short guide about frosting cakes with buttercream.\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def tiny_index(
    tiny_project: Path,
) -> Tuple[BM25Index, List[IndexedChunk]]:
    """Build the tiny corpus index and return it with its records.

    Args:
        tiny_project: Project root containing ``data/raw/tiny``.

    Returns:
        The built index and its chunk records.
    """
    index_corpus(IndexConfig(), show_progress=False)
    index, chunks, _ = load_index("data/processed")
    return index, chunks


@pytest.fixture
def tiny_retriever(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> Retriever:
    """Wrap the tiny index in a Retriever.

    Args:
        tiny_index: Built index and its chunk records.

    Returns:
        A retriever over the tiny corpus.
    """
    index, chunks = tiny_index
    return Retriever(index, chunks)
