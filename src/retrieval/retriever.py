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
        if not index.is_built:
            raise ValueError(
                "cannot retrieve from an index that has not been built"
            )
        if len(chunks) != index.doc_count:
            raise ValueError(
                f"received {len(chunks)} chunk records for "
                f"{index.doc_count} documents"
            )
        self._index = index
        self._chunks: Tuple[IndexedChunk, ...] = tuple(chunks)

    @property
    def doc_count(self) -> int:
        """Number of documents available for retrieval."""
        return self._index.doc_count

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
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    results: List[MinimalSearchResults] = []
    bar = tqdm(
        total=len(dataset.rag_questions),
        desc="Searching",
        unit="question",
        disable=not show_progress,
    )
    try:
        for question in dataset.rag_questions:
            results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=retriever.search(
                        question.question, k
                    ),
                )
            )
            bar.update(1)
    finally:
        bar.close()
    return StudentSearchResults(search_results=results, k=k)


__all__ = ["Retriever", "run_dataset_search"]
