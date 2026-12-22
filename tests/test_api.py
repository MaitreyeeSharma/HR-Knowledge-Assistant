from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fakes import FakeEncoder, FakeGenerator
from hr_assistant import __version__
from hr_assistant.api import create_app
from hr_assistant.api.middleware import REQUEST_ID_HEADER
from hr_assistant.config import Settings
from hr_assistant.generator import GenerationError

ClientFactory = Callable[..., TestClient]


def assert_error(response: Any, status_code: int, code: str) -> dict[str, Any]:
    assert response.status_code == status_code
    body: dict[str, Any] = response.json()
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    assert body["request_id"] == response.headers.get(REQUEST_ID_HEADER, body["request_id"])
    return body


class TestOperations:
    def test_health(self, client: TestClient) -> None:
        assert client.get("/health").json() == {
            "status": "ok",
            "version": __version__,
            "documents": 3,
            "passages": 3,
            "hybrid_retrieval": False,
            "generation": False,
        }

    def test_health_reports_optional_capabilities(self, client_factory: ClientFactory) -> None:
        client = client_factory(encoder=FakeEncoder(), generator=FakeGenerator())
        body = client.get("/health").json()
        assert body["hybrid_retrieval"] is True
        assert body["generation"] is True

    def test_documents(self, client: TestClient) -> None:
        documents = client.get("/documents").json()["documents"]
        assert [document["name"] for document in documents] == [
            "learning.md",
            "leave.md",
            "recruitment.md",
        ]
        assert documents[0] == {"name": "learning.md", "pages": 1, "passages": 1}

    def test_service_not_ready_before_startup(self, settings: Settings) -> None:
        client = TestClient(create_app(settings))  # lifespan not entered
        assert_error(client.get("/health"), 503, "service_not_ready")

    def test_request_id_is_echoed(self, client: TestClient) -> None:
        response = client.get("/health", headers={REQUEST_ID_HEADER: "trace-123"})
        assert response.headers[REQUEST_ID_HEADER] == "trace-123"

    @pytest.mark.parametrize("inbound", [None, "has spaces", "x" * 200])
    def test_request_id_is_generated_when_missing_or_unsafe(
        self, client: TestClient, inbound: str | None
    ) -> None:
        headers = {REQUEST_ID_HEADER: inbound} if inbound else {}
        request_id = client.get("/health", headers=headers).headers[REQUEST_ID_HEADER]
        assert request_id != inbound
        assert len(request_id) == 32


class TestAsk:
    def test_returns_cited_passages(self, client: TestClient) -> None:
        response = client.post("/ask", json={"question": "How many days of annual leave accrue?"})

        assert response.status_code == 200
        body = response.json()
        assert body["mode"] == "retrieved_passages"
        assert body["sources"][0]["document"] == "leave.md"
        assert body["sources"][0]["citation"] == 1
        assert set(body["sources"][0]) == {"citation", "id", "document", "page", "text", "score"}
        assert "20 days" in body["answer"]

    def test_abstains_on_unrelated_question(self, client: TestClient) -> None:
        body = client.post("/ask", json={"question": "quantum neutron wavelength"}).json()
        assert body["mode"] == "insufficient_evidence"
        assert body["sources"] == []

    @pytest.mark.parametrize(
        "filters",
        [
            {"document": "learning.md"},
            {"documents": ["learning.md", "recruitment.md"]},
            {"page_from": 2},
        ],
    )
    def test_filters_exclude_evidence(self, client: TestClient, filters: dict[str, Any]) -> None:
        body = client.post("/ask", json={"question": "annual leave", **filters}).json()
        assert body["sources"] == []

    def test_documents_filter_includes_match(self, client: TestClient) -> None:
        payload = {"question": "annual leave", "documents": ["leave.md"], "page_from": 1}
        body = client.post("/ask", json=payload).json()
        assert {source["document"] for source in body["sources"]} == {"leave.md"}

    @pytest.mark.parametrize(
        "filters",
        [{"document": "missing.pdf"}, {"documents": ["leave.md", "missing.pdf"]}],
    )
    def test_unknown_document_is_404(self, client: TestClient, filters: dict[str, Any]) -> None:
        response = client.post("/ask", json={"question": "annual leave", **filters})
        body = assert_error(response, 404, "document_not_found")
        assert "missing.pdf" in body["error"]["message"]

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"question": ""},
            {"question": "   "},
            {"question": "x" * 1501},
            {"question": "leave", "limit": 0},
            {"question": "leave", "limit": 11},
            {"question": "leave", "page_from": 0},
            {"question": "leave", "page_from": 3, "page_to": 2},
            {"question": "leave", "documents": []},
            {"question": "leave", "unexpected": True},
        ],
    )
    def test_invalid_requests_are_422(self, client: TestClient, payload: dict[str, Any]) -> None:
        body = assert_error(client.post("/ask", json=payload), 422, "validation_error")
        assert body["error"]["details"]

    def test_generated_answer(self, client_factory: ClientFactory) -> None:
        generator = FakeGenerator(answer="Employees accrue 20 days [1].")
        client = client_factory(generator=generator)

        body = client.post("/ask", json={"question": "annual leave accrual"}).json()

        assert body["mode"] == "generated"
        assert body["answer"] == "Employees accrue 20 days [1]."
        assert len(generator.calls) == 1

    def test_generation_failure_is_503(self, client_factory: ClientFactory) -> None:
        client = client_factory(generator=FakeGenerator(error=GenerationError("down")))
        response = client.post("/ask", json={"question": "annual leave"})
        assert_error(response, 503, "generation_unavailable")

    def test_hybrid_retrieval(self, client_factory: ClientFactory) -> None:
        client = client_factory(encoder=FakeEncoder())
        body = client.post("/ask", json={"question": "pto entitlement"}).json()
        assert [source["document"] for source in body["sources"]] == ["leave.md"]

    def test_unexpected_errors_use_error_envelope(self, client_factory: ClientFactory) -> None:
        client = client_factory(
            generator=FakeGenerator(error=RuntimeError("boom")), raise_server_exceptions=False
        )
        response = client.post("/ask", json={"question": "annual leave"})
        body = assert_error(response, 500, "internal_error")
        assert "boom" not in body["error"]["message"]


class TestEvaluation:
    def test_benchmark(self, client: TestClient) -> None:
        body = client.get("/evaluation").json()
        assert body["k"] == 3
        assert body["questions"] == 7
        assert body["recall_at_k"] >= 0.8
        assert body["abstention_rate"] == 1

    def test_custom_k(self, client: TestClient) -> None:
        assert client.get("/evaluation", params={"k": 1}).json()["k"] == 1

    def test_invalid_k_is_422(self, client: TestClient) -> None:
        assert_error(client.get("/evaluation", params={"k": 0}), 422, "validation_error")

    def test_unavailable_for_custom_corpus(
        self, client_factory: ClientFactory, custom_corpus: Path
    ) -> None:
        client = client_factory(Settings(policy_dir=custom_corpus, log_level="WARNING"))
        assert_error(client.get("/evaluation"), 409, "benchmark_unavailable")
        assert client.get("/documents").json()["documents"][0]["name"] == "handbook.txt"


class TestInterfaceAndSchema:
    def test_index_page(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "Policy search" in response.text
        assert "\u00e2\u20ac" not in response.text  # no mojibake

    @pytest.mark.parametrize(
        ("path", "content_type"),
        [("/static/app.js", "javascript"), ("/static/styles.css", "text/css")],
    )
    def test_static_assets(self, client: TestClient, path: str, content_type: str) -> None:
        response = client.get(path)
        assert response.status_code == 200
        assert content_type in response.headers["content-type"]

    def test_unknown_route_uses_error_envelope(self, client: TestClient) -> None:
        assert_error(client.get("/missing"), 404, "not_found")

    def test_wrong_method_uses_error_envelope(self, client: TestClient) -> None:
        assert_error(client.get("/ask"), 405, "method_not_allowed")

    def test_openapi_schema(self, client: TestClient) -> None:
        schema = client.get("/openapi.json").json()

        assert schema["info"]["version"] == __version__
        assert {"/health", "/documents", "/ask", "/evaluation"} <= set(schema["paths"])
        assert "/" not in schema["paths"]
        components = set(schema["components"]["schemas"])
        assert {
            "AskRequest",
            "AskResponse",
            "DocumentsResponse",
            "ErrorResponse",
            "EvaluationResponse",
            "HealthResponse",
        } <= components
        ask = schema["paths"]["/ask"]["post"]["responses"]
        assert ask["200"]["content"]["application/json"]["schema"]["$ref"].endswith("AskResponse")
        assert {"404", "422", "503"} <= set(ask)

    def test_every_route_declares_a_response_model(self, client: TestClient) -> None:
        schema = client.get("/openapi.json").json()
        for path, operations in schema["paths"].items():
            for method, operation in operations.items():
                content = operation["responses"]["200"]["content"]["application/json"]
                assert "$ref" in content["schema"], f"{method.upper()} {path}"
