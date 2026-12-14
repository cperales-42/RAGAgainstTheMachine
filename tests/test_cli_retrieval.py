"""Tests for the search and search_dataset CLI commands."""
import re
from pathlib import Path
from typing import List, Tuple

import fire
import pytest

from src.cli import Rag
from src.config import IndexConfig
from src.indexing import BM25Index, index_corpus
from src.io_utils import save_model
from src.models import (
    AnsweredQuestion,
    IndexedChunk,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)

_SOURCE_LINE = re.compile(r"^data/raw/tiny/\S+ \[\d+:\d+\]$")


def _write_dataset(path: Path, dataset: RagDataset) -> None:
    """Write a RagDataset to disk for a CLI invocation.

    Args:
        path: Destination JSON path.
        dataset: Dataset to serialise.
    """
    save_model(dataset, path)


def _two_question_dataset() -> RagDataset:
    """Build a small dataset with one matching question per file.

    Returns:
        A dataset whose questions hit the tiny corpus.
    """
    return RagDataset(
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


def test_case96_search_prints_source_lines(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 96: search prints one path/span line per source."""
    fire.Fire(
        Rag,
        command=["search", "quixotic", "--k", "3"],
        name="rag",
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines
    assert all(_SOURCE_LINE.match(line) for line in lines)
    assert any("alpha.py" in line for line in lines)


def test_case97_search_k_one_prints_one_line(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 97: --k 1 prints exactly one source line."""
    fire.Fire(
        Rag,
        command=["search", "quixotic", "--k", "1"],
        name="rag",
    )
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_case98_search_k_zero_prints_nothing(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 98: --k 0 prints nothing and exits successfully."""
    fire.Fire(
        Rag,
        command=["search", "quixotic", "--k", "0"],
        name="rag",
    )
    assert capsys.readouterr().out == ""


def test_case99_whitespace_query_prints_nothing(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 99: a whitespace query is handled without a traceback."""
    fire.Fire(
        Rag,
        command=["search", "   ", "--k", "5"],
        name="rag",
    )
    assert capsys.readouterr().out == ""


def test_case100_missing_index_exits_cleanly(
    tiny_project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 100: a missing index exits 1 with no traceback."""
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=["search", "quixotic", "--k", "3"],
            name="rag",
        )
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out


def test_case101_custom_index_directory(
    tiny_project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 101: --index_directory reads a non-default index."""
    index_corpus(
        IndexConfig(processed_path="out/idx"), show_progress=False
    )
    fire.Fire(
        Rag,
        command=[
            "search",
            "quixotic",
            "--k",
            "1",
            "--index_directory",
            "out/idx",
        ],
        name="rag",
    )
    assert capsys.readouterr().out.splitlines()


def test_case102_search_dataset_writes_basename(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 102: the output file keeps the dataset basename."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    assert Path("out/results/questions.json").is_file()


def test_case103_output_validates_as_search_results(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 103: the written JSON validates as StudentSearchResults."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    output = Path("out/results/questions.json")
    model = StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert len(model.search_results) == 2


def test_case104_output_records_k_and_count(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 104: output k and result count match the invocation."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
            "--k",
            "3",
        ],
        name="rag",
    )
    output = Path("out/results/questions.json")
    model = StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert model.k == 3
    assert len(model.search_results) == 2


def test_case105_output_paths_and_spans(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 105: output paths are verbatim and spans stay within limits."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    output = Path("out/results/questions.json")
    model = StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    for result in model.search_results:
        for source in result.retrieved_sources:
            assert source.file_path.startswith("data/raw/tiny/")
            width = (
                source.last_character_index
                - source.first_character_index
            )
            assert 0 < width <= 2000


def test_case106_creates_nested_save_directory(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 106: missing nested output directories are created."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "deep/nested/results",
        ],
        name="rag",
    )
    assert Path("deep/nested/results/questions.json").is_file()


def test_case107_missing_dataset_exits_cleanly(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 107: a missing dataset exits 1 and writes nothing."""
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=[
                "search_dataset",
                "--dataset_path",
                "datasets/missing.json",
                "--save_directory",
                "out/missing",
            ],
            name="rag",
        )
    assert error.value.code == 1
    assert capsys.readouterr().err.startswith("error:")
    assert not Path("out/missing/missing.json").exists()


def test_case108_malformed_dataset_exits_cleanly(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 108: malformed JSON exits 1 with a clean message."""
    dataset_path = Path("datasets/bad.json")
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text("{", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=[
                "search_dataset",
                "--dataset_path",
                str(dataset_path),
                "--save_directory",
                "out/bad",
            ],
            name="rag",
        )
    assert error.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_case109_empty_dataset_writes_empty_results(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 109: an empty dataset produces a valid empty output."""
    dataset_path = Path("datasets/empty.json")
    _write_dataset(dataset_path, RagDataset(rag_questions=[]))
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    output = Path("out/results/empty.json")
    model = StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert model.search_results == []


def test_case110_k_zero_writes_empty_sources(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 110: --k 0 keeps questions with empty source lists."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
            "--k",
            "0",
        ],
        name="rag",
    )
    output = Path("out/results/questions.json")
    model = StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert model.k == 0
    assert all(
        result.retrieved_sources == []
        for result in model.search_results
    )


def test_case111_negative_k_exits_cleanly(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 111: a negative k exits 1 without writing output."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=[
                "search_dataset",
                "--dataset_path",
                str(dataset_path),
                "--save_directory",
                "out/negative",
                "--k=-1",
            ],
            name="rag",
        )
    assert error.value.code == 1
    assert capsys.readouterr().err.startswith("error:")
    assert not Path("out/negative/questions.json").exists()


def test_case112_answered_dataset_is_accepted(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 112: an AnsweredQuestions dataset is accepted."""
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
    dataset_path = Path("datasets/answered.json")
    _write_dataset(dataset_path, dataset)
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    output = Path("out/results/answered.json")
    assert StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    ).search_results


def test_case113_success_message(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 113: the success message names the written file."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    assert (
        "Saved student_search_results to "
        "out/results/questions.json"
    ) in capsys.readouterr().out


def test_case114_duplicate_ids_are_written_twice(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 114: duplicate question ids produce duplicate entries."""
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="dup", question="quixotic"),
            UnansweredQuestion(question_id="dup", question="frosting"),
        ]
    )
    dataset_path = Path("datasets/dupes.json")
    _write_dataset(dataset_path, dataset)
    fire.Fire(
        Rag,
        command=[
            "search_dataset",
            "--dataset_path",
            str(dataset_path),
            "--save_directory",
            "out/results",
        ],
        name="rag",
    )
    output = Path("out/results/dupes.json")
    model = StudentSearchResults.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert [
        result.question_id for result in model.search_results
    ] == ["dup", "dup"]


def test_case115_repeated_runs_are_byte_identical(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
) -> None:
    """Case 115: repeated runs produce identical JSON bytes."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    command = [
        "search_dataset",
        "--dataset_path",
        str(dataset_path),
        "--save_directory",
        "out/results",
    ]
    fire.Fire(Rag, command=command, name="rag")
    output = Path("out/results/questions.json")
    first = output.read_bytes()
    fire.Fire(Rag, command=command, name="rag")
    assert output.read_bytes() == first


def test_case116_search_has_docstring() -> None:
    """Case 116: the search command has a non-empty docstring."""
    assert Rag.search.__doc__


def test_case117_search_dataset_has_docstring() -> None:
    """Case 117: the search_dataset command has a non-empty docstring."""
    assert Rag.search_dataset.__doc__


def test_case118_wrong_dataset_root_exits_cleanly(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 118: a JSON array as dataset root exits 1 cleanly."""
    dataset_path = Path("datasets/wrong.json")
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=[
                "search_dataset",
                "--dataset_path",
                str(dataset_path),
                "--save_directory",
                "out/wrong",
            ],
            name="rag",
        )
    assert error.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_case119_missing_question_field_exits_cleanly(
    tiny_index: Tuple[BM25Index, List[IndexedChunk]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 119: a question without text exits 1 cleanly."""
    dataset_path = Path("datasets/invalid.json")
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text(
        '{"rag_questions": [{"question_id": "q1"}]}',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=[
                "search_dataset",
                "--dataset_path",
                str(dataset_path),
                "--save_directory",
                "out/invalid",
            ],
            name="rag",
        )
    assert error.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_case120_missing_index_exits_cleanly(
    tiny_project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Case 120: search_dataset with no index exits 1 and writes nothing."""
    dataset_path = Path("datasets/questions.json")
    _write_dataset(dataset_path, _two_question_dataset())
    with pytest.raises(SystemExit) as error:
        fire.Fire(
            Rag,
            command=[
                "search_dataset",
                "--dataset_path",
                str(dataset_path),
                "--save_directory",
                "out/noindex",
            ],
            name="rag",
        )
    assert error.value.code == 1
    assert capsys.readouterr().err.startswith("error:")
    assert not Path("out/noindex/questions.json").exists()
