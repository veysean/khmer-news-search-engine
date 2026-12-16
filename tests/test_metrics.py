from math import log2

import pytest

from evaluation.metrics import (
    average_precision,
    f1_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevant_set,
    set_f1,
    set_precision,
    set_recall,
)

# d6 is judged relevant but not retrieved; d5 is judged non-relevant.
RANKED = ["d1", "d2", "d3", "d4", "d5"]
GRADES = {"d1": 2, "d3": 1, "d5": 0, "d6": 2}
RELEVANT = relevant_set(GRADES)


def test_relevant_set():
    assert RELEVANT == {"d1", "d3", "d6"}


def test_precision_issue_example():
    assert precision_at_k(["d1", "d2", "d3"], relevant_set({"d1": 2, "d3": 0}), k=3) == pytest.approx(1 / 3)


@pytest.mark.parametrize(("k", "expected"), [(1, 1.0), (3, 2 / 3), (10, 2 / 10)])
def test_precision_at_k(k, expected):
    assert precision_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


@pytest.mark.parametrize(("k", "expected"), [(1, 1 / 3), (3, 2 / 3), (10, 2 / 3)])
def test_recall_at_k(k, expected):
    assert recall_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


@pytest.mark.parametrize(("k", "expected"), [(1, 0.5), (3, 2 / 3)])
def test_f1_at_k(k, expected):
    assert f1_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


def test_average_precision():
    assert average_precision(RANKED, RELEVANT) == pytest.approx((1 / 1 + 2 / 3) / 3)


def test_ndcg_at_k():
    dcg = 2 / log2(2) + 1 / log2(4)
    idcg = 2 / log2(2) + 2 / log2(3) + 1 / log2(4)
    assert ndcg_at_k(RANKED, GRADES, k=3) == pytest.approx(dcg / idcg)


def test_ndcg_perfect_ranking():
    assert ndcg_at_k(["d1", "d6", "d3"], GRADES, k=10) == pytest.approx(1.0)


def test_ndcg_unjudged_counts_as_zero():
    assert ndcg_at_k(["x", "d1"], {"d1": 2}, k=2) == pytest.approx(1 / log2(3))


@pytest.mark.parametrize(
    ("ranked", "k", "expected"),
    [(RANKED, 10, 1.0), (["d2", "d4", "d3"], 10, 1 / 3), (["d2", "d4", "d3"], 2, 0.0)],
)
def test_reciprocal_rank(ranked, k, expected):
    assert reciprocal_rank(ranked, RELEVANT, k) == pytest.approx(expected)


def test_set_metrics():
    retrieved = {"d1", "d2", "d3", "d4"}
    assert set_precision(retrieved, RELEVANT) == pytest.approx(2 / 4)
    assert set_recall(retrieved, RELEVANT) == pytest.approx(2 / 3)
    assert set_f1(retrieved, RELEVANT) == pytest.approx(4 / 7)


@pytest.mark.parametrize(
    "value",
    [
        precision_at_k([], RELEVANT, 10),
        precision_at_k(RANKED, RELEVANT, 0),
        recall_at_k(RANKED, set(), 10),
        f1_at_k(["d2"], RELEVANT, 1),
        average_precision(RANKED, set()),
        ndcg_at_k(RANKED, {"d1": 0}, 10),
        ndcg_at_k(RANKED, {}, 10),
        reciprocal_rank([], RELEVANT, 10),
        set_precision(set(), RELEVANT),
        set_recall(RELEVANT, set()),
        set_f1(set(), set()),
    ],
)
def test_division_by_zero_returns_zero(value):
    assert value == 0.0
