
import pytest
from math import log10, sqrt

from indexing.inverted_index import InvertedIndex
from retrieval.tfidf import TfidfRetriever


@pytest.fixture
def index():
    docs = {
        "doc_01": ["apple", "apple", "banana"],
        "doc_02": ["apple"],
        "doc_03": ["banana", "banana", "banana"],
    }

    return InvertedIndex.build(docs)


@pytest.fixture
def retriever(index):
    return TfidfRetriever(index)


def test_document_norms(retriever):
    """Verify precomputed document L2 norms."""

    idf = log10(3 / 2)

    expected_doc_01 = sqrt(
        ((1 + log10(2)) * idf) ** 2 + idf ** 2
    )
    expected_doc_02 = idf
    expected_doc_03 = (1 + log10(3)) * idf

    assert retriever.doc_norms["doc_01"] == pytest.approx(expected_doc_01)
    assert retriever.doc_norms["doc_02"] == pytest.approx(expected_doc_02)
    assert retriever.doc_norms["doc_03"] == pytest.approx(expected_doc_03)


def test_search_ranking(retriever):
    """Documents should be ranked by cosine similarity."""

    results = retriever.search(["apple", "banana"])

    assert len(results) == 3

    # doc_01 contains both query terms
    assert results[0][0] == "doc_01"

    # doc_02 and doc_03 have equal scores.
    assert results[1][0] == "doc_02"
    assert results[2][0] == "doc_03"


def test_cosine_similarity_score(retriever):
    """Verify cosine similarity mathematically."""
    results = retriever.search(["apple", "banana"])

    idf = log10(3 / 2)
    apple_weight = 1 + log10(2)

    query_norm = sqrt(2) * idf
    doc_norm = sqrt(apple_weight ** 2 + 1) * idf

    expected_score = (
        (apple_weight + 1) * idf ** 2
    ) / (query_norm * doc_norm)

    assert results[0][1] == pytest.approx(expected_score)


def test_unknown_query_term(retriever):
    """Unknown terms should not crash the retriever."""

    results = retriever.search(["unknown"])

    assert results == []


def test_empty_query(retriever):
    """An empty query should return no results."""

    assert retriever.search([]) == []


def test_k_zero(retriever):
    """k=0 should return an empty list."""

    assert retriever.search(["apple"], k=0) == []


def test_k_limit(retriever):
    """The number of returned documents should not exceed k."""

    results = retriever.search(["apple", "banana"], k=2)

    assert len(results) == 2


def test_scores_between_zero_and_one(retriever):
    """Cosine similarity should be between 0 and 1."""

    results = retriever.search(["apple", "banana"])

    for doc_id, score in results:
        assert 0 <= score <= 1


def test_empty_index():
    """An empty index should not crash."""

    idx = InvertedIndex()
    retriever = TfidfRetriever(idx)

    assert retriever.search(["apple"]) == []
