"""BM25 on top of indexing.InvertedIndex. Default k1=1.2, b=0.75 (config/preprocessing_config.json);
tune ONLY on the 10 pilot queries, never on the 40 test queries.

Exact formula (tests/test_ranking.py checks hand-computed values):
    idf(t) = ln( (N - df + 0.5) / (df + 0.5) + 1 )
    score(q, d) = sum over DISTINCT query terms t in d of
                  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
Return only documents with score > 0, sorted by score desc, then doc_id asc.
"""

from collections.abc import Sequence

from indexing.inverted_index import InvertedIndex


class BM25Retriever:
    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75):
        self.index = index
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        raise NotImplementedError("TODO: BM25 idf")

    def search(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[str, float]]:
        """Top-k (doc_id, score) for already-analyzed query tokens."""
        raise NotImplementedError("TODO: BM25 search")
