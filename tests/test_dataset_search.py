"""Tests for batch dataset search in src.retrieval.retriever."""
import pytest

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from src.retrieval import Retriever, run_dataset_search


def test_case85_preserves_order_ids_and_questions(
    tiny_retriever: Retriever,
) -> None:
    """Case 85: one result per question in input order."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(
                question_id="q1",
                question="quixotic tokenizer",
            ),
            UnansweredQuestion(
                question_id="q2",
                question="frosting guide",
            ),
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 3, show_progress=False
    )
    assert [item.question_id for item in result.search_results] == [
        "q1",
        "q2",
    ]
    assert [item.question for item in result.search_results] == [
        "quixotic tokenizer",
        "frosting guide",
    ]


def test_case86_records_k_and_limits_sources(
    tiny_retriever: Retriever,
) -> None:
    """Case 86: output k is the requested k and sources never exceed it."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="quixotic")
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 2, show_progress=False
    )
    assert result.k == 2
    assert all(
        len(item.retrieved_sources) <= 2
        for item in result.search_results
    )


def test_case87_sources_match_direct_search(
    tiny_retriever: Retriever,
) -> None:
    """Case 87: each result equals a direct retriever search."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="quixotic")
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 3, show_progress=False
    )
    assert result.search_results[0].retrieved_sources == (
        tiny_retriever.search("quixotic", 3)
    )


def test_case88_k_zero_produces_empty_sources(
    tiny_retriever: Retriever,
) -> None:
    """Case 88: k=0 keeps every question with no retrieved sources."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="quixotic")
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 0, show_progress=False
    )
    assert result.k == 0
    assert result.search_results[0].retrieved_sources == []


def test_case89_negative_k_raises(
    tiny_retriever: Retriever,
) -> None:
    """Case 89: a negative k raises before producing results."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="quixotic")
        ]
    )
    with pytest.raises(ValueError, match="k must be >= 0"):
        run_dataset_search(
            dataset, tiny_retriever, -1, show_progress=False
        )


def test_case90_empty_dataset_returns_empty_results(
    tiny_retriever: Retriever,
) -> None:
    """Case 90: an empty dataset yields empty results and keeps k."""
    result = run_dataset_search(
        RagDataset(rag_questions=[]),
        tiny_retriever,
        10,
        show_progress=False,
    )
    assert result.search_results == []
    assert result.k == 10


def test_case91_accepts_answered_questions(
    tiny_retriever: Retriever,
) -> None:
    """Case 91: AnsweredQuestion entries are accepted."""
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="frosting guide",
                sources=[
                    MinimalSource(
                        file_path="data/raw/tiny/guide.md",
                        first_character_index=0,
                        last_character_index=10,
                    )
                ],
                answer="Use buttercream.",
            )
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 2, show_progress=False
    )
    assert len(result.search_results) == 1
    assert result.search_results[0].question_id == "q1"


def test_case92_empty_question_keeps_entry(
    tiny_retriever: Retriever,
) -> None:
    """Case 92: an empty question still produces one empty result."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="")
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 5, show_progress=False
    )
    assert len(result.search_results) == 1
    assert result.search_results[0].retrieved_sources == []


def test_case93_duplicate_ids_are_preserved(
    tiny_retriever: Retriever,
) -> None:
    """Case 93: duplicate question ids remain separate results."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="dup", question="quixotic"),
            UnansweredQuestion(question_id="dup", question="frosting"),
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 2, show_progress=False
    )
    assert [item.question_id for item in result.search_results] == [
        "dup",
        "dup",
    ]


def test_case94_model_round_trip(
    tiny_retriever: Retriever,
) -> None:
    """Case 94: the result round-trips through JSON validation."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="quixotic")
        ]
    )
    result = run_dataset_search(
        dataset, tiny_retriever, 3, show_progress=False
    )
    restored = StudentSearchResults.model_validate_json(
        result.model_dump_json()
    )
    assert restored == result


def test_case95_repeated_runs_are_deterministic(
    tiny_retriever: Retriever,
) -> None:
    """Case 95: two runs with the same inputs produce equal models."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="q1", question="quixotic")
        ]
    )
    first = run_dataset_search(
        dataset, tiny_retriever, 3, show_progress=False
    )
    second = run_dataset_search(
        dataset, tiny_retriever, 3, show_progress=False
    )
    assert first == second
