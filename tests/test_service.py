import pytest

from fakes import FakeGenerator
from hr_assistant.retrieval import Retriever, SearchFilters
from hr_assistant.service import INSUFFICIENT_EVIDENCE_ANSWER, AnswerMode, KnowledgeAssistant


def test_returns_cited_passages_by_default(assistant: KnowledgeAssistant) -> None:
    result = assistant.answer("How many days of annual leave accrue?")

    assert result.mode is AnswerMode.RETRIEVED_PASSAGES
    assert result.sources[0].document == "leave.md"
    assert "20 days" in result.answer
    assert result.answer.startswith("[1] ")
    assert [source.citation for source in result.sources] == list(range(1, len(result.sources) + 1))
    assert result.latency_ms >= 0


def test_abstains_without_evidence(assistant: KnowledgeAssistant) -> None:
    result = assistant.answer("quantum neutron wavelength")

    assert result.mode is AnswerMode.INSUFFICIENT_EVIDENCE
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.sources == []


def test_document_filter_can_exclude_all_evidence(assistant: KnowledgeAssistant) -> None:
    result = assistant.answer(
        "annual leave", filters=SearchFilters(documents=frozenset({"learning.md"}))
    )
    assert result.sources == []
    assert result.mode is AnswerMode.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_blank_question_is_rejected(assistant: KnowledgeAssistant, question: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        assistant.answer(question)


def test_limit_is_respected(assistant: KnowledgeAssistant) -> None:
    assert len(assistant.answer("employees portal", limit=1).sources) <= 1


def test_generator_receives_retrieved_hits(retriever: Retriever) -> None:
    generator = FakeGenerator(answer="Twenty days [1].")
    assistant = KnowledgeAssistant(retriever, generator)

    result = assistant.answer("How many days of annual leave accrue?", limit=2)

    assert result.mode is AnswerMode.GENERATED
    assert result.answer == "Twenty days [1]."
    question, hits = generator.calls[0]
    assert question == "How many days of annual leave accrue?"
    assert [hit.passage.id for hit in hits] == [source.id for source in result.sources]


def test_generator_not_called_without_evidence(retriever: Retriever) -> None:
    generator = FakeGenerator()
    result = KnowledgeAssistant(retriever, generator).answer("quantum neutron wavelength")

    assert result.mode is AnswerMode.INSUFFICIENT_EVIDENCE
    assert generator.calls == []
