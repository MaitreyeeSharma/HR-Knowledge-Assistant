import json
from collections.abc import Callable

import httpx
import pytest

from hr_assistant.documents import Passage
from hr_assistant.generator import (
    CHAT_ENDPOINT,
    SYSTEM_PROMPT,
    UNCITED_ANSWER_FALLBACK,
    GenerationError,
    OllamaGenerator,
    build_context,
    has_valid_citations,
)
from hr_assistant.retrieval import Hit

Handler = Callable[[httpx.Request], httpx.Response]

HITS = [
    Hit(Passage("leave.md:1:1", "leave.md", 1, "Employees accrue 20 days of annual leave."), 0.5),
    Hit(Passage("leave.md:1:2", "leave.md", 1, "Unused leave carryover is five days."), 0.3),
]


def chat_response(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})


def make_generator(handler: Handler, *, max_retries: int = 2) -> OllamaGenerator:
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama.test")
    return OllamaGenerator("test-model", client=client, max_retries=max_retries, backoff_seconds=0)


@pytest.mark.parametrize(
    ("answer", "valid"),
    [
        ("Employees accrue 20 days [1].", True),
        ("Accrual is 20 days [1] and carryover five [2].", True),
        ("No citation at all.", False),
        ("Out of range [3].", False),
        ("Zero is not a citation [0].", False),
        ("Mixed [1] and invalid [9].", False),
    ],
)
def test_has_valid_citations(answer: str, valid: bool) -> None:
    assert has_valid_citations(answer, source_count=2) is valid


def test_build_context_numbers_passages() -> None:
    context = build_context(HITS)
    assert context.startswith("[1] Employees accrue")
    assert "\n\n[2] Unused leave" in context


def test_returns_cited_answer_and_sends_expected_payload() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return chat_response("  Employees accrue 20 days [1].  ")

    answer = make_generator(handler).generate("How much leave?", HITS)

    assert answer == "Employees accrue 20 days [1]."
    assert len(requests) == 1
    assert requests[0].url.path == CHAT_ENDPOINT
    body = json.loads(requests[0].content)
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "[2] Unused leave carryover" in body["messages"][1]["content"]
    assert body["messages"][1]["content"].endswith("QUESTION:\nHow much leave?")


@pytest.mark.parametrize("content", ["Twenty days.", "Twenty days [7]."])
def test_rejects_answers_with_missing_or_invalid_citations(content: str) -> None:
    generator = make_generator(lambda request: chat_response(content))
    assert generator.generate("How much leave?", HITS) == UNCITED_ANSWER_FALLBACK


def test_retries_server_errors_then_succeeds() -> None:
    statuses = iter([503, 500, 200])
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        calls.append(status)
        return chat_response("Answer [1].") if status == 200 else httpx.Response(status)

    assert make_generator(handler).generate("q", HITS) == "Answer [1]."
    assert calls == [503, 500, 200]


def test_gives_up_after_max_retries() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(502)

    with pytest.raises(GenerationError, match="502"):
        make_generator(handler, max_retries=1).generate("q", HITS)
    assert len(calls) == 2


def test_client_errors_are_not_retried() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(GenerationError, match="404"):
        make_generator(handler).generate("q", HITS)
    assert len(calls) == 1


def test_transport_errors_are_retried_then_raised() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(GenerationError, match="unreachable"):
        make_generator(handler, max_retries=2).generate("q", HITS)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, json=["not", "an", "object"]),
    ],
)
def test_malformed_responses_raise(response: httpx.Response) -> None:
    generator = make_generator(lambda request: response)
    with pytest.raises(GenerationError):
        generator.generate("q", HITS)


def test_negative_retries_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        OllamaGenerator("model", max_retries=-1)


def test_close_only_closes_owned_client() -> None:
    shared = httpx.Client(transport=httpx.MockTransport(lambda request: chat_response("x")))
    OllamaGenerator("model", client=shared).close()
    assert not shared.is_closed

    owned = OllamaGenerator("model", base_url="http://ollama.test")
    owned.close()
    assert owned._client.is_closed
