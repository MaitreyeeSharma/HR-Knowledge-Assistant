import pytest

from fakes import FakeEncoder
from hr_assistant.documents import Passage
from hr_assistant.retrieval import (
    LEXICAL_THRESHOLD,
    RRF_K,
    Retriever,
    SearchFilters,
)


@pytest.mark.parametrize(
    ("query", "expected_document"),
    [
        ("How many days of annual leave accrue?", "leave.md"),
        ("interview feedback scorecard", "recruitment.md"),
        ("professional course reimbursement receipt", "learning.md"),
    ],
)
def test_lexical_top_hit(retriever: Retriever, query: str, expected_document: str) -> None:
    hits = retriever.search(query)
    assert hits[0].passage.document == expected_document
    assert all(hit.score >= LEXICAL_THRESHOLD for hit in hits)


@pytest.mark.parametrize("query", ["quantum neutron wavelength", "How do I fix a carburetor?"])
def test_off_topic_queries_abstain(retriever: Retriever, query: str) -> None:
    assert retriever.search(query) == []


def test_results_are_sorted_and_limited(retriever: Retriever) -> None:
    hits = retriever.search("employees portal approval", limit=2)
    assert len(hits) <= 2
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_search_is_deterministic(retriever: Retriever) -> None:
    first = retriever.search("annual leave requests")
    assert retriever.search("annual leave requests") == first


def test_document_filter(retriever: Retriever) -> None:
    filters = SearchFilters(documents=frozenset({"learning.md"}))
    assert retriever.search("annual leave", filters=filters) == []
    leave_only = SearchFilters(documents=frozenset({"leave.md"}))
    assert {
        hit.passage.document for hit in retriever.search("annual leave", filters=leave_only)
    } == {"leave.md"}


@pytest.mark.parametrize(
    ("page_from", "page_to", "expected_pages"),
    [(None, None, [1, 2, 3]), (2, None, [2, 3]), (None, 2, [1, 2]), (2, 2, [2])],
)
def test_page_filter(page_from: int | None, page_to: int | None, expected_pages: list[int]) -> None:
    passages = [
        Passage(f"guide.pdf:{page}:1", "guide.pdf", page, f"overtime approval page {page}")
        for page in (1, 2, 3)
    ]
    retriever = Retriever(passages)

    hits = retriever.search(
        "overtime approval", limit=10, filters=SearchFilters(page_from=page_from, page_to=page_to)
    )

    assert sorted(hit.passage.page for hit in hits) == expected_pages


def test_filters_reject_inverted_page_range() -> None:
    with pytest.raises(ValueError, match="page_from"):
        SearchFilters(page_from=3, page_to=2)


def test_limit_must_be_positive(retriever: Retriever) -> None:
    with pytest.raises(ValueError, match="limit"):
        retriever.search("annual leave", limit=0)


def test_requires_passages() -> None:
    with pytest.raises(ValueError, match="No passages"):
        Retriever([])


def test_document_listing(retriever: Retriever) -> None:
    assert retriever.documents == ["learning.md", "leave.md", "recruitment.md"]
    assert retriever.is_hybrid is False


class TestHybridRetrieval:
    @pytest.fixture
    def hybrid(self, passages: list[Passage], fake_encoder: FakeEncoder) -> Retriever:
        return Retriever(passages, fake_encoder)

    def test_corpus_is_encoded_once(self, hybrid: Retriever, fake_encoder: FakeEncoder) -> None:
        assert hybrid.is_hybrid
        assert fake_encoder.calls == 1
        hybrid.search("annual leave")
        assert fake_encoder.calls == 2

    def test_semantic_match_without_lexical_overlap(
        self, retriever: Retriever, hybrid: Retriever
    ) -> None:
        # "pto" and "entitlement" do not occur in the corpus, so TF-IDF abstains...
        assert retriever.search("pto entitlement") == []
        # ...but the semantic signal clears its threshold for the leave policy.
        hits = hybrid.search("pto entitlement")
        assert [hit.passage.document for hit in hits] == ["leave.md"]

    def test_rank_fusion_scores(self, hybrid: Retriever) -> None:
        hits = hybrid.search("annual leave")
        assert hits[0].passage.document == "leave.md"
        # First in both the lexical and the semantic ranking.
        assert hits[0].score == pytest.approx(2 / (RRF_K + 1))

    def test_off_topic_query_abstains(self, hybrid: Retriever) -> None:
        assert hybrid.search("How do I fix a carburetor?") == []

    def test_filters_apply_before_fusion(self, hybrid: Retriever) -> None:
        filters = SearchFilters(documents=frozenset({"learning.md"}))
        assert hybrid.search("pto entitlement", filters=filters) == []
