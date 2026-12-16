"""BM25 on top of indexing.InvertedIndex. Default k1=1.2, b=0.75 (config/preprocessing_config.json);
tune ONLY on the 10 pilot queries, never on the 40 test queries.

Exact formula (tests/test_ranking.py checks hand-computed values):
    idf(t) = ln( (N - df + 0.5) / (df + 0.5) + 1 )
    score(q, d) = sum over DISTINCT query terms t in d of
                  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
Return only documents with score > 0, sorted by score desc, then doc_id asc.
"""

import heapq
import math
from collections.abc import Sequence

from indexing.inverted_index import InvertedIndex


class BM25Retriever:
    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75):
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be in [0, 1], got {b}")
        self.index = index
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        """ln((N - df + 0.5) / (df + 0.5) + 1); always > 0, ln(2) for any term of an empty index."""
        n = self.index.num_docs
        df = self.index.df(term)
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def search(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[str, float]]:
        """Top-k (doc_id, score) for already-analyzed query tokens."""
        if k <= 0:
            return []
        avgdl = self.index.avgdl  # computed once per query, not once per posting
        if avgdl == 0:  # empty index, or only empty documents: nothing can match
            return []

        k1, b = self.k1, self.b
        scores: dict[str, float] = {}
        for term in dict.fromkeys(query_tokens):  # distinct terms, first-occurrence order
            postings = self.index.postings(term)
            if not postings:  # term not in the index
                continue
            idf = self.idf(term)
            for p in postings:
                norm = k1 * (1 - b + b * self.index.doc_len(p.doc_id) / avgdl)
                scores[p.doc_id] = scores.get(p.doc_id, 0.0) + idf * p.tf * (k1 + 1) / (p.tf + norm)

        ranked = ((doc_id, score) for doc_id, score in scores.items() if score > 0)
        return heapq.nsmallest(k, ranked, key=lambda item: (-item[1], item[0]))
