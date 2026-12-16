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

import math
from collections.abc import Mapping, Sequence


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def _dcg(gains: Sequence[int]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    return sum(doc in relevant for doc in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    return sum(doc in relevant for doc in ranked[:k]) / len(relevant)


def f1_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    return _f1(precision_at_k(ranked, relevant, k), recall_at_k(ranked, relevant, k))


def average_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int = 10) -> float:
    """`grades` = the query's judged documents {doc_id: 0/1/2}; unjudged docs count as 0."""
    dcg = _dcg([grades.get(doc, 0) for doc in ranked[:k]])
    idcg = _dcg(sorted(grades.values(), reverse=True)[:k])
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1 / i
    return 0.0


def set_precision(retrieved: set[str], relevant: set[str]) -> float:
    return len(retrieved & relevant) / len(retrieved) if retrieved else 0.0


def set_recall(retrieved: set[str], relevant: set[str]) -> float:
    return len(retrieved & relevant) / len(relevant) if relevant else 0.0


def set_f1(retrieved: set[str], relevant: set[str]) -> float:
    return _f1(set_precision(retrieved, relevant), set_recall(retrieved, relevant))


def relevant_set(grades: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, rel in grades.items() if rel >= 1}
