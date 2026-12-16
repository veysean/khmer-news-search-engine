"""One entry point for every retrieval method, used by both demo/app.py and evaluation/evaluate.py.

    engine = SearchEngine()
    engine.search("សេដ្ឋកិច្ច", method="bm25", tokenizer="khmernltk", k=10)

Add new methods (bonus: dense, hybrid RRF, reranking) to METHODS and to SearchEngine.search.
"""

from functools import cache
from pathlib import Path

from common.jsonl import read_jsonl
from common.paths import CORPUS_PATH, INDEX_DIR
from indexing.boolean_search import boolean_search
from indexing.inverted_index import InvertedIndex
from preprocessing.config import load_config
from preprocessing.tokenization import analyze
from retrieval.bm25 import BM25Retriever
from retrieval.tfidf import TfidfRetriever

METHODS = ("boolean", "tfidf", "bm25")


class SearchEngine:
    def __init__(self, corpus_path: Path = CORPUS_PATH, index_dir: Path = INDEX_DIR):
        self.docs = {r["doc_id"]: r for r in read_jsonl(corpus_path)} if corpus_path.exists() else {}
        self.index_dir = index_dir

    @cache  # noqa: B019 (one engine per process)
    def index(self, tokenizer: str) -> InvertedIndex:
        return InvertedIndex.load(self.index_dir / f"{tokenizer}.json")

    @cache  # noqa: B019
    def _retriever(self, method: str, tokenizer: str) -> TfidfRetriever | BM25Retriever:
        index = self.index(tokenizer)
        if method == "tfidf":
            return TfidfRetriever(index)
        return BM25Retriever(index, **load_config()["bm25"])  # k1, b tuned in #31

    def rank(self, query: str, method: str, tokenizer: str, k: int = 10) -> list[tuple[str, float]]:
        """(doc_id, score) pairs. Boolean results are unranked: newest first (undated last), score 1.0."""
        if method == "boolean":
            ids = boolean_search(self.index(tokenizer), query, analyze=lambda t: analyze(t, tokenizer))
            return [(doc_id, 1.0) for doc_id in self._newest_first(ids)[:k]]
        if method in ("tfidf", "bm25"):
            return self._retriever(method, tokenizer).search(analyze(query, tokenizer), k)
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")

    def _newest_first(self, ids) -> list[str]:
        # Sort by doc_id first so equal dates keep a stable order.
        by_id = sorted(ids)
        return sorted(by_id, key=lambda d: self.docs.get(d, {}).get("published_date") or "", reverse=True)

    def search(self, query: str, method: str = "bm25", tokenizer: str = "khmernltk", k: int = 10) -> list[dict]:
        """Ranked results with the corpus record merged in (title, url, source_site, ...)."""
        return [
            {**self.docs.get(doc_id, {"doc_id": doc_id}), "score": score}
            for doc_id, score in self.rank(query, method, tokenizer, k)
        ]
