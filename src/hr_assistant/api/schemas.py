"""Request and response models; these define the public OpenAPI contract."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hr_assistant.retrieval import SearchFilters
from hr_assistant.service import AnswerMode

MAX_QUESTION_LENGTH = 1500
MAX_SOURCES = 10
DEFAULT_SOURCES = 3
MAX_DOCUMENT_FILTERS = 50


class HealthResponse(BaseModel):
    """Liveness and index summary."""

    status: Literal["ok"] = "ok"
    version: str
    documents: int = Field(description="Number of indexed documents.")
    passages: int = Field(description="Number of indexed passages.")
    hybrid_retrieval: bool = Field(description="Whether semantic rank fusion is enabled.")
    generation: bool = Field(description="Whether local LLM generation is enabled.")


class DocumentInfo(BaseModel):
    """Catalog entry for one indexed document."""

    name: str
    pages: int = Field(description="Pages that contain extractable text.")
    passages: int


class DocumentsResponse(BaseModel):
    """Indexed documents, sorted by name."""

    documents: list[DocumentInfo]


class AskRequest(BaseModel):
    """A policy question with optional metadata filters."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"question": "How many days of annual leave accrue?", "limit": 3},
                {
                    "question": "How is interview feedback recorded?",
                    "documents": ["recruitment.md"],
                    "page_from": 1,
                    "page_to": 2,
                },
            ]
        },
    )

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    document: str | None = Field(
        default=None, description="Restrict the search to one document (shorthand for documents)."
    )
    documents: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_DOCUMENT_FILTERS,
        description="Restrict the search to these documents.",
    )
    page_from: int | None = Field(default=None, ge=1, description="Inclusive first page.")
    page_to: int | None = Field(default=None, ge=1, description="Inclusive last page.")
    limit: int = Field(default=DEFAULT_SOURCES, ge=1, le=MAX_SOURCES, description="Max sources.")

    @field_validator("question")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question cannot be blank")
        return value

    @model_validator(mode="after")
    def _check_page_range(self) -> Self:
        if (
            self.page_from is not None
            and self.page_to is not None
            and self.page_from > self.page_to
        ):
            raise ValueError("page_from must be less than or equal to page_to")
        return self

    def requested_documents(self) -> frozenset[str] | None:
        """Union of ``document`` and ``documents``, or ``None`` when unrestricted."""
        names = set(self.documents or [])
        if self.document is not None:
            names.add(self.document)
        return frozenset(names) or None

    def to_filters(self) -> SearchFilters:
        """Translate the request into retrieval filters."""
        return SearchFilters(
            documents=self.requested_documents(),
            page_from=self.page_from,
            page_to=self.page_to,
        )


class SourceModel(BaseModel):
    """A cited passage. ``score`` is a ranking score, not a calibrated confidence."""

    citation: int = Field(description="1-based number used as [n] in the answer.")
    id: str
    document: str
    page: int
    text: str
    score: float


class AskResponse(BaseModel):
    """Answer with its evidence."""

    answer: str
    mode: AnswerMode
    sources: list[SourceModel]
    latency_ms: float


class CaseResultModel(BaseModel):
    """Outcome of one benchmark question."""

    question: str
    expected: str | None = Field(description="Expected document, or null if off-topic.")
    retrieved: list[str]
    rank: int | None
    success: bool


class EvaluationResponse(BaseModel):
    """Retrieval benchmark metrics over the bundled fictional corpus."""

    k: int
    questions: int
    recall_at_k: float | None
    mrr: float | None
    abstention_rate: float | None
    results: list[CaseResultModel]


class ErrorBody(BaseModel):
    """Machine-readable error code, human-readable message and optional details."""

    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Envelope used for every non-2xx response."""

    error: ErrorBody
    request_id: str | None = None
