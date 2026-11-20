"""Evaluation metrics. Judgments are graded 0/1/2; a document is RELEVANT when rel >= 1.

Definitions (tests/test_metrics.py checks hand-computed values):
    P@k    = (# relevant in top k) / k                  (always divide by k, even if fewer results)
    R@k    = (# relevant in top k) / (# relevant judged for the query)
    F1@k   = 2 P R / (P + R), 0 if P + R == 0
    AP     = (sum of P@i at each rank i holding a relevant doc) / (# relevant judged); MAP = mean AP
    nDCG@k = DCG@k / IDCG@k, DCG = sum rel_i / log2(i + 1) with graded rel (linear gain),
             IDCG from the query's judged grades sorted desc
    RR@k   = 1 / rank of the first relevant doc in the top k, 0 if none; MRR@10 = mean RR@10
Boolean search returns an unranked set, so it uses set precision/recall/F1 instead.
Any division by zero returns 0.0.
"""

from collections.abc import Mapping, Sequence


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    raise NotImplementedError("TODO: P@k")


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    raise NotImplementedError("TODO: R@k")


def f1_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    raise NotImplementedError("TODO: F1@k")


def average_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    raise NotImplementedError("TODO: AP")


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int = 10) -> float:
    """`grades` = the query's judged documents {doc_id: 0/1/2}; unjudged docs count as 0."""
    raise NotImplementedError("TODO: nDCG@k")


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    raise NotImplementedError("TODO: RR@k")


def set_precision(retrieved: set[str], relevant: set[str]) -> float:
    raise NotImplementedError("TODO: set precision")


def set_recall(retrieved: set[str], relevant: set[str]) -> float:
    raise NotImplementedError("TODO: set recall")


def set_f1(retrieved: set[str], relevant: set[str]) -> float:
    raise NotImplementedError("TODO: set F1")


def relevant_set(grades: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, rel in grades.items() if rel >= 1}
