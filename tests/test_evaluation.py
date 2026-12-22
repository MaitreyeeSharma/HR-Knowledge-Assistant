import json
from pathlib import Path

import pytest

from hr_assistant.evaluation import (
    BENCHMARK,
    BenchmarkCase,
    CaseResult,
    abstention_rate,
    evaluate,
    first_relevant_rank,
    main,
    mean_reciprocal_rank,
    recall_at_k,
    render_markdown,
)
from hr_assistant.retrieval import Retriever


def case(expected: str | None, retrieved: list[str]) -> CaseResult:
    rank = first_relevant_rank(retrieved, expected) if expected else None
    success = rank is not None if expected else not retrieved
    return CaseResult("q", expected, retrieved, rank, success)


def test_benchmark_on_builtin_corpus(retriever: Retriever) -> None:
    report = evaluate(retriever)

    assert report.questions == len(BENCHMARK) == 7
    assert report.k == 3
    assert report.recall_at_k is not None and report.recall_at_k >= 0.8
    assert report.abstention_rate == 1
    assert report.mrr is not None and 0 < report.mrr <= 1


@pytest.mark.parametrize(
    ("retrieved", "expected_rank"),
    [(["a.md", "b.md"], 1), (["b.md", "a.md"], 2), (["b.md", "c.md"], None), ([], None)],
)
def test_first_relevant_rank(retrieved: list[str], expected_rank: int | None) -> None:
    assert first_relevant_rank(retrieved, "a.md") == expected_rank


def test_metrics() -> None:
    results = [
        case("a.md", ["a.md"]),  # rank 1
        case("a.md", ["b.md", "a.md"]),  # rank 2
        case("a.md", ["b.md"]),  # miss
        case(None, []),  # abstained
        case(None, ["b.md"]),  # answered an off-topic question
    ]

    assert recall_at_k(results) == pytest.approx(2 / 3)
    assert mean_reciprocal_rank(results) == pytest.approx((1 + 0.5 + 0) / 3)
    assert abstention_rate(results) == pytest.approx(0.5)


def test_metrics_are_undefined_without_cases() -> None:
    only_negative = [case(None, [])]
    only_positive = [case("a.md", ["a.md"])]
    assert recall_at_k(only_negative) is None
    assert mean_reciprocal_rank(only_negative) is None
    assert abstention_rate(only_positive) is None


def test_custom_cases_and_k(retriever: Retriever) -> None:
    cases = [BenchmarkCase("annual leave carryover", "leave.md")]
    report = evaluate(retriever, cases, k=1)
    assert report.k == 1
    assert report.results[0].rank == 1
    assert report.abstention_rate is None


def test_render_markdown(retriever: Retriever) -> None:
    markdown = render_markdown(evaluate(retriever))
    assert markdown.startswith("## Retrieval benchmark")
    assert "| Recall@3 |" in markdown
    assert "| MRR |" in markdown
    assert markdown.count("\n| pass |") + markdown.count("\n| miss |") == 7


class TestCli:
    @pytest.mark.parametrize(
        ("fmt", "marker"),
        [("text", "Recall@3:"), ("markdown", "| Recall@3 |"), ("json", '"recall_at_k"')],
    )
    def test_formats(self, capsys: pytest.CaptureFixture[str], fmt: str, marker: str) -> None:
        assert main(["--format", fmt]) == 0
        assert marker in capsys.readouterr().out

    def test_json_output_is_parseable(self, capsys: pytest.CaptureFixture[str]) -> None:
        main(["--format", "json", "--k", "2"])
        report = json.loads(capsys.readouterr().out)
        assert report["k"] == 2
        assert len(report["results"]) == 7

    def test_thresholds_pass(self) -> None:
        assert main(["--min-recall", "0.8", "--min-abstention", "1.0"]) == 0

    def test_threshold_failure_sets_exit_code(self) -> None:
        assert main(["--min-recall", "1.01"]) == 1

    def test_refuses_custom_corpus(
        self, monkeypatch: pytest.MonkeyPatch, custom_corpus: Path
    ) -> None:
        monkeypatch.setenv("HR_ASSISTANT_POLICY_DIR", str(custom_corpus))
        with pytest.raises(SystemExit) as exc_info:
            main([])
        assert exc_info.value.code == 2
