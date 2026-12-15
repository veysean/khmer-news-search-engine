import json
import math

import pytest

from common.paths import CONFIG_DIR
from indexing.inverted_index import InvertedIndex
from retrieval.bm25 import BM25Retriever

# Toy collection used for the hand-computed scores below.
#   d1 = a b a       dl = 3
#   d2 = a c         dl = 2
#   d3 = b c c d     dl = 4
#   d4 = (empty)     dl = 0
# N = 4, avgdl = (3 + 2 + 4 + 0) / 4 = 2.25
# df: a = 2, b = 2, c = 2, d = 1
#
# With k1 = 1.2, b = 0.75 the length part K(dl) = k1 * (1 - b + b * dl / avgdl) is
#   K(3) = 1.2 * (0.25 + 0.75 * 3 / 2.25) = 1.2 * 1.25      = 1.5
#   K(2) = 1.2 * (0.25 + 0.75 * 2 / 2.25) = 1.2 * 0.916667  = 1.1
#   K(4) = 1.2 * (0.25 + 0.75 * 4 / 2.25) = 1.2 * 1.583333  = 1.9
DOCS = {
    "d1": ["a", "b", "a"],
    "d2": ["a", "c"],
    "d3": ["b", "c", "c", "d"],
    "d4": [],
}

LN2 = 0.6931471805599453  # idf of a term with df = 2: ln((4 - 2 + 0.5) / (2 + 0.5) + 1) = ln(2)
IDF_D = 1.2039728043259361  # idf of d (df = 1): ln((4 - 1 + 0.5) / (1 + 0.5) + 1) = ln(10 / 3)


@pytest.fixture
def bm25():
    return BM25Retriever(InvertedIndex.build(DOCS))


def scores(results):
    return dict(results)


# ---------- idf ----------


def test_idf_hand_computed(bm25):
    assert bm25.idf("a") == pytest.approx(LN2)
    assert bm25.idf("d") == pytest.approx(IDF_D)
    # Missing term, df = 0: ln((4 - 0 + 0.5) / 0.5 + 1) = ln(10)
    assert bm25.idf("missing") == pytest.approx(2.302585092994046)


def test_idf_positive_even_for_term_in_every_document():
    # df = N = 2: ln((2 - 2 + 0.5) / (2 + 0.5) + 1) = ln(1.2) = 0.18232 > 0
    bm25 = BM25Retriever(InvertedIndex.build({"x": ["t"], "y": ["t", "u"]}))
    assert bm25.idf("t") == pytest.approx(0.1823215567939546)
    assert bm25.idf("t") > 0


def test_rarer_term_has_higher_idf(bm25):
    assert bm25.idf("d") > bm25.idf("a")


# ---------- scores ----------


def test_single_term_scores_hand_computed(bm25):
    # d1: tf=2, K=1.5 -> ln2 * 2 * 2.2 / (2 + 1.5) = 0.693147 * 1.257143 = 0.871385
    # d2: tf=1, K=1.1 -> ln2 * 1 * 2.2 / (1 + 1.1) = 0.693147 * 1.047619 = 0.726154
    results = bm25.search(["a"])
    assert [doc_id for doc_id, _ in results] == ["d1", "d2"]
    assert scores(results)["d1"] == pytest.approx(0.8713850841)
    assert scores(results)["d2"] == pytest.approx(0.7261542273)


def test_multi_term_scores_are_summed(bm25):
    # d2: c tf=1, K=1.1 -> ln2 * 2.2 / 2.1                        = 0.726154
    # d3: c tf=2, K=1.9 -> ln2 * 4.4 / 3.9          = 0.782012
    #     d tf=1, K=1.9 -> ln(10/3) * 2.2 / 2.9     = 0.913359    -> 1.695371
    results = bm25.search(["c", "d"])
    assert [doc_id for doc_id, _ in results] == ["d3", "d2"]
    assert scores(results)["d3"] == pytest.approx(0.7820122293 + 0.9133586791)
    assert scores(results)["d2"] == pytest.approx(0.7261542273)


def test_default_parameters_match_config():
    with open(CONFIG_DIR / "preprocessing_config.json", encoding="utf-8") as f:
        config = json.load(f)["bm25"]
    bm25 = BM25Retriever(InvertedIndex())
    assert (bm25.k1, bm25.b) == (1.2, 0.75) == (config["k1"], config["b"])


# ---------- length normalization ----------


def test_shorter_document_wins_at_equal_tf():
    index = InvertedIndex.build({"short": ["t", "x"], "long": ["t", "x", "y", "z", "w", "v"]})
    results = BM25Retriever(index).search(["t"])
    assert [doc_id for doc_id, _ in results] == ["short", "long"]
    assert results[0][1] > results[1][1]


def test_b_zero_disables_length_normalization():
    # b = 0 -> K = k1 = 1.2 for every document; d1 (tf=2): ln2 * 4.4 / 3.2 = 0.953077
    index = InvertedIndex.build(DOCS)
    results = BM25Retriever(index, b=0.0).search(["a"])
    assert scores(results)["d1"] == pytest.approx(LN2 * 4.4 / 3.2)
    assert scores(results)["d2"] == pytest.approx(LN2 * 2.2 / 2.2)  # = ln2: tf=1 with K = k1

    equal = InvertedIndex.build({"short": ["t"], "long": ["t", "x", "y", "z"]})
    s = scores(BM25Retriever(equal, b=0.0).search(["t"]))
    assert s["short"] == pytest.approx(s["long"])


def test_b_one_full_length_normalization(bm25):
    # b = 1 -> K = k1 * dl / avgdl; d1: K = 1.2 * 3 / 2.25 = 1.6 -> ln2 * 4.4 / 3.6 = 0.847180
    results = BM25Retriever(bm25.index, b=1.0).search(["a"])
    assert scores(results)["d1"] == pytest.approx(LN2 * 4.4 / 3.6)


def test_k1_zero_ignores_tf(bm25):
    # k1 = 0 -> tf * 1 / tf = 1, so every matching doc scores exactly idf
    s = scores(BM25Retriever(bm25.index, k1=0.0).search(["a"]))
    assert s["d1"] == pytest.approx(LN2)
    assert s["d2"] == pytest.approx(LN2)


# ---------- edge cases ----------


def test_empty_query(bm25):
    assert bm25.search([]) == []


def test_missing_terms(bm25):
    assert bm25.search(["missing"]) == []
    # A missing term adds nothing to the other terms' scores.
    assert bm25.search(["missing", "a"]) == bm25.search(["a"])


def test_repeated_query_terms_count_once(bm25):
    assert bm25.search(["a", "a", "a"]) == bm25.search(["a"])
    assert bm25.search(["d", "c", "d"]) == bm25.search(["c", "d"])


def test_empty_document_never_returned(bm25):
    for term in ("a", "b", "c", "d"):
        assert "d4" not in scores(bm25.search([term], k=10))


def test_empty_index():
    bm25 = BM25Retriever(InvertedIndex())
    assert bm25.search(["a"]) == []
    assert bm25.idf("a") == pytest.approx(math.log(2))  # N = df = 0, no division by zero


def test_index_of_only_empty_documents():
    bm25 = BM25Retriever(InvertedIndex.build({"e1": [], "e2": []}))  # avgdl = 0
    assert bm25.search(["a"]) == []


def test_k_limits_results(bm25):
    assert len(bm25.search(["a", "b", "c"], k=2)) == 2
    assert bm25.search(["a"], k=0) == []
    assert bm25.search(["a"], k=-1) == []
    assert len(bm25.search(["a"], k=100)) == 2  # never more than the matching docs


def test_invalid_parameters():
    with pytest.raises(ValueError):
        BM25Retriever(InvertedIndex(), k1=-0.1)
    with pytest.raises(ValueError):
        BM25Retriever(InvertedIndex(), b=1.5)


# ---------- deterministic ranking ----------


def test_ties_broken_by_doc_id():
    # Identical documents get identical scores; insert out of order to make sure sorting decides.
    index = InvertedIndex.build({"z": ["t", "x"], "m": ["t", "x"], "a": ["t", "x"], "b": ["x"]})
    results = BM25Retriever(index).search(["t"])
    assert [doc_id for doc_id, _ in results] == ["a", "m", "z"]
    assert len({score for _, score in results}) == 1


def test_sorted_by_score_descending(bm25):
    results = bm25.search(["a", "b", "c", "d"], k=10)
    keys = [(-score, doc_id) for doc_id, score in results]
    assert keys == sorted(keys)
    assert all(score > 0 for _, score in results)


def test_query_term_order_does_not_change_ranking(bm25):
    forward = bm25.search(["a", "b", "c", "d"])
    backward = bm25.search(["d", "c", "b", "a"])
    assert [doc_id for doc_id, _ in forward] == [doc_id for doc_id, _ in backward]
    for (_, s1), (_, s2) in zip(forward, backward, strict=True):
        assert s1 == pytest.approx(s2)


def test_same_results_after_save_and_load(bm25, tmp_path):
    path = tmp_path / "index.json"
    bm25.index.save(path)
    reloaded = BM25Retriever(InvertedIndex.load(path))
    assert reloaded.search(["c", "d"]) == bm25.search(["c", "d"])
