from hr_assistant.bootstrap import DocumentSummary, build_container, summarise
from hr_assistant.config import Settings
from hr_assistant.documents import Passage
from hr_assistant.generator import OllamaGenerator


def test_summarise_counts_pages_and_passages() -> None:
    passages = [
        Passage("b.pdf:1:1", "b.pdf", 1, "x"),
        Passage("b.pdf:1:2", "b.pdf", 1, "y"),
        Passage("b.pdf:3:1", "b.pdf", 3, "z"),
        Passage("a.md:1:1", "a.md", 1, "w"),
    ]
    assert summarise(passages) == [
        DocumentSummary("a.md", pages=1, passages=1),
        DocumentSummary("b.pdf", pages=2, passages=3),
    ]


def test_container_without_optional_models(settings: Settings) -> None:
    container = build_container(settings)

    assert container.assistant.generator is None
    assert not container.assistant.retriever.is_hybrid
    assert container.document_names == {"learning.md", "leave.md", "recruitment.md"}
    container.close()


def test_container_builds_and_closes_ollama_generator() -> None:
    settings = Settings(
        ollama_model="llama3.2",
        ollama_url="http://ollama.test:11434",
        ollama_timeout=5,
        ollama_max_retries=0,
    )

    container = build_container(settings)
    generator = container.assistant.generator

    assert isinstance(generator, OllamaGenerator)
    assert generator.model == "llama3.2"
    assert generator.max_retries == 0
    container.close()
    assert generator._client.is_closed
