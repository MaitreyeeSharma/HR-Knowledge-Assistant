"""Deterministic retrieval benchmark over the bundled fictional corpus.

The benchmark scores retrieval (is the right document found, and how high?) and
abstention (are off-topic questions declined?). It does not score generated text.

Run it from the command line with ``hr-assistant-eval`` or
``python -m hr_assistant.evaluation``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from hr_assistant.bootstrap import build_retriever
from hr_assistant.config import Settings
from hr_assistant.retrieval import Retriever

DEFAULT_K = 3


@dataclass(frozen=True)
class BenchmarkCase:
    """A labeled question; ``expected_document`` is ``None`` for off-topic questions."""

    question: str
    expected_document: str | None


BENCHMARK: tuple[BenchmarkCase, ...] = (
    BenchmarkCase("How many days of annual leave accrue?", "leave.md"),
    BenchmarkCase("What is unused annual leave carryover?", "leave.md"),
    BenchmarkCase("When should course completion certificates be submitted?", "learning.md"),
    BenchmarkCase("How do I request professional course reimbursement?", "learning.md"),
    BenchmarkCase("What is the process for approving a hiring requisition?", "recruitment.md"),
    BenchmarkCase("How is interview feedback recorded?", "recruitment.md"),
    BenchmarkCase("How do I fix a carburetor?", None),
)


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one benchmark case."""

    question: str
    expected: str | None
    retrieved: list[str]
    rank: int | None
    success: bool


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate metrics; a metric is ``None`` when no case of that kind exists."""

    k: int
    questions: int
    recall_at_k: float | None
    mrr: float | None
    abstention_rate: float | None
    results: list[CaseResult]


def first_relevant_rank(retrieved: Sequence[str], expected: str) -> int | None:
    """Return the 1-based rank of the first ``expected`` document, or ``None``."""
    for rank, document in enumerate(retrieved, start=1):
        if document == expected:
            return rank
    return None


def recall_at_k(results: Sequence[CaseResult]) -> float | None:
    """Share of answerable questions whose expected document was retrieved in the top k."""
    relevant = [result for result in results if result.expected is not None]
    if not relevant:
        return None
    return sum(result.rank is not None for result in relevant) / len(relevant)


def mean_reciprocal_rank(results: Sequence[CaseResult]) -> float | None:
    """Mean of ``1 / rank`` of the first expected document (0 when it is missing)."""
    relevant = [result for result in results if result.expected is not None]
    if not relevant:
        return None
    return sum(1 / result.rank if result.rank else 0.0 for result in relevant) / len(relevant)


def abstention_rate(results: Sequence[CaseResult]) -> float | None:
    """Share of off-topic questions for which nothing was retrieved."""
    negatives = [result for result in results if result.expected is None]
    if not negatives:
        return None
    return sum(not result.retrieved for result in negatives) / len(negatives)


def evaluate(
    retriever: Retriever,
    cases: Sequence[BenchmarkCase] = BENCHMARK,
    k: int = DEFAULT_K,
) -> EvaluationReport:
    """Run every case through ``retriever`` and compute the aggregate metrics."""
    results: list[CaseResult] = []
    for case in cases:
        retrieved = [hit.passage.document for hit in retriever.search(case.question, k)]
        rank: int | None = None
        if case.expected_document is None:
            success = not retrieved
        else:
            rank = first_relevant_rank(retrieved, case.expected_document)
            success = rank is not None
        results.append(CaseResult(case.question, case.expected_document, retrieved, rank, success))
    return EvaluationReport(
        k=k,
        questions=len(results),
        recall_at_k=recall_at_k(results),
        mrr=mean_reciprocal_rank(results),
        abstention_rate=abstention_rate(results),
        results=results,
    )


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _decimal(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown(report: EvaluationReport) -> str:
    """Render the report as GitHub-flavoured Markdown (used for CI job summaries)."""
    lines = [
        "## Retrieval benchmark",
        "",
        f"{report.questions} labeled questions over the bundled fictional corpus, k = {report.k}.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Recall@{report.k} | {_percent(report.recall_at_k)} |",
        f"| MRR | {_decimal(report.mrr)} |",
        f"| Negative-query abstention | {_percent(report.abstention_rate)} |",
        "",
        "| Result | Question | Expected | Retrieved |",
        "|---|---|---|---|",
    ]
    for result in report.results:
        status = "pass" if result.success else "miss"
        expected = result.expected or "(abstain)"
        retrieved = ", ".join(result.retrieved) or "(none)"
        lines.append(f"| {status} | {result.question} | {expected} | {retrieved} |")
    return "\n".join(lines) + "\n"


def render_text(report: EvaluationReport) -> str:
    """Render the report as plain text for terminals."""
    lines = [
        f"Recall@{report.k}: {_percent(report.recall_at_k)}",
        f"MRR: {_decimal(report.mrr)}",
        f"Abstention: {_percent(report.abstention_rate)}",
    ]
    for result in report.results:
        lines.append(f"  [{'pass' if result.success else 'miss'}] {result.question}")
    return "\n".join(lines) + "\n"


def _below(value: float | None, minimum: float | None) -> bool:
    return minimum is not None and (value is None or value < minimum)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point. Returns a non-zero exit code if a threshold is missed."""
    parser = argparse.ArgumentParser(description="Run the built-in retrieval benchmark.")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="cut-off rank (default: 3)")
    parser.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    parser.add_argument("--min-recall", type=float, help="fail if Recall@k is below this")
    parser.add_argument("--min-abstention", type=float, help="fail if abstention is below this")
    args = parser.parse_args(argv)

    settings = Settings()
    if not settings.uses_builtin_corpus:
        parser.error("the benchmark is only defined for the bundled corpus; unset POLICY_DIR")
    report = evaluate(build_retriever(settings), k=args.k)

    if args.format == "json":
        print(json.dumps(asdict(report), indent=2))
    elif args.format == "markdown":
        print(render_markdown(report), end="")
    else:
        print(render_text(report), end="")

    failed = _below(report.recall_at_k, args.min_recall) or _below(
        report.abstention_rate, args.min_abstention
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
