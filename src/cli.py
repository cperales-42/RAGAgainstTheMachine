"""Command-line interface for the RAG pipeline."""
import sys
from pathlib import Path

from src.config import (
    DEFAULT_B,
    DEFAULT_CORPUS_PATH,
    DEFAULT_K,
    DEFAULT_K1,
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    DEFAULT_PROCESSED_PATH,
    DEFAULT_WEIGHT_BODY,
    DEFAULT_WEIGHT_HEADER,
    DEFAULT_WEIGHT_PATH,
    IndexConfig,
)
from src.indexing.indexer import index_corpus
from src.indexing.storage import load_index
from src.io_utils import load_rag_dataset, save_model, to_posix_path
from src.retrieval.retriever import Retriever, run_dataset_search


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


class Rag:
    """RAG against the machine: index a corpus and answer questions."""

    def index(
        self,
        corpus_path: str = DEFAULT_CORPUS_PATH,
        processed_path: str = DEFAULT_PROCESSED_PATH,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        weight_body: float = DEFAULT_WEIGHT_BODY,
        weight_header: float = DEFAULT_WEIGHT_HEADER,
        weight_path: float = DEFAULT_WEIGHT_PATH,
    ) -> None:
        """Build the lexical index over the corpus.

        Args:
            corpus_path: Corpus directory, relative to the project root.
            processed_path: Directory receiving the index artifacts.
            max_chunk_size: Maximum characters per chunk (never
                exceeded; the evaluator rejects longer sources).
            overlap: Characters shared by consecutive sliding windows.
            k1: BM25 term-frequency saturation parameter.
            b: BM25 length-normalization parameter in [0, 1].
            weight_body: BM25F weight of the chunk body field.
            weight_header: BM25F weight of the header field.
            weight_path: BM25F weight of the path field.

        Raises:
            SystemExit: Status 1 after printing ``error: ...`` to stderr
                when the configuration or the corpus is invalid.
        """
        try:
            config = IndexConfig(
                corpus_path=corpus_path,
                processed_path=processed_path,
                max_chunk_size=max_chunk_size,
                overlap=overlap,
                k1=k1,
                b=b,
                weight_body=weight_body,
                weight_header=weight_header,
                weight_path=weight_path,
            )
            stats = index_corpus(config)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(1) from None
        print(
            f"Ingestion complete! Indexed {stats.chunks_indexed} chunks "
            f"from {stats.files_indexed} files "
            f"under {stats.index_directory} "
            f"in {stats.elapsed_seconds:.1f}s"
        )
        return None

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
            SystemExit: Status 1 after printing ``error: ...`` to stderr
                when ``k`` is negative or the index cannot be loaded.
        """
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
        return None

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = DEFAULT_K,
        index_directory: str = DEFAULT_PROCESSED_PATH,
    ) -> None:
        """Search a whole dataset and write a StudentSearchResults file.

        Args:
            dataset_path: Input RagDataset JSON, answered or unanswered.
            save_directory: Output directory; created recursively if missing.
            k: Sources requested per question; must be >= 0.
            index_directory: Directory holding the persisted index.

        Raises:
            SystemExit: Status 1 after printing ``error: ...`` to stderr
                for an invalid ``k``, a missing or malformed dataset, a
                missing or corrupt index, or an unwritable destination.
        """
        destination = (
            Path(save_directory) / Path(dataset_path).name
        )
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
        return None


__all__ = ["Rag"]
