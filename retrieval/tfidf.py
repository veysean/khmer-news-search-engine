"""TF-IDF with cosine similarity, on top of indexing.InvertedIndex.

Exact formula (tests/test_ranking.py checks hand-computed values):
    w(t, d) = (1 + log10(tf)) * log10(N / df)      for tf > 0, else 0
    w(t, q) = (1 + log10(qtf)) * log10(N / df)     query terms with df == 0 are ignored
    score(q, d) = (w_q . w_d) / (|w_q| * |w_d|)    |w_d| over ALL terms of d (precompute once)
Return only documents with score > 0, sorted by score desc, then doc_id asc.
"""

from collections.abc import Sequence

from indexing.inverted_index import InvertedIndex


class TfidfRetriever:
    def __init__(self, index: InvertedIndex):
        self.index = index
        # TODO: precompute document vector norms here.

    def search(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[str, float]]:
        """Top-k (doc_id, cosine score) for already-analyzed query tokens."""
        raise NotImplementedError("TODO: TF-IDF cosine search")
