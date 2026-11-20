"""Own positional inverted index: term -> df + postings (doc_id, tf, positions), plus document lengths.

Build one index per tokenization (see indexing/build_index.py). TF-IDF, BM25 and Boolean search
all read from this class, so keep the public methods below stable.
Specified by tests/test_index.py.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Posting:
    doc_id: str
    tf: int
    positions: tuple[int, ...]  # 0-based token positions in the analyzed document


class InvertedIndex:
    def __init__(self, tokenizer: str = "whitespace"):
        self.tokenizer = tokenizer  # which analyze() tokenizer built this index
        self._postings: dict[str, list[Posting]] = {}  # postings sorted by doc_id
        self._doc_len: dict[str, int] = {}  # doc_id -> number of tokens

    @classmethod
    def build(cls, docs: Mapping[str, Sequence[str]], tokenizer: str = "whitespace") -> "InvertedIndex":
        """Index already-analyzed documents: {doc_id: tokens}."""
        index = cls(tokenizer)
        for doc_id, tokens in docs.items():
            index.add_document(doc_id, tokens)
        return index

    def add_document(self, doc_id: str, tokens: Sequence[str]) -> None:
        """Add one document. Adding the same doc_id twice is an error (ValueError)."""
        raise NotImplementedError("TODO: add_document")

    def postings(self, term: str) -> list[Posting]:
        """Postings of `term` sorted by doc_id; [] for unknown terms."""
        raise NotImplementedError("TODO: postings")

    def df(self, term: str) -> int:
        """Number of documents containing `term`."""
        raise NotImplementedError("TODO: df")

    def doc_len(self, doc_id: str) -> int:
        raise NotImplementedError("TODO: doc_len")

    @property
    def doc_ids(self) -> list[str]:
        """All indexed doc_ids, sorted."""
        raise NotImplementedError("TODO: doc_ids")

    @property
    def num_docs(self) -> int:
        raise NotImplementedError("TODO: num_docs")

    @property
    def avgdl(self) -> float:
        """Average document length in tokens (0.0 for an empty index)."""
        raise NotImplementedError("TODO: avgdl")

    def vocabulary(self) -> list[str]:
        """All terms, sorted."""
        raise NotImplementedError("TODO: vocabulary")

    def save(self, path: str | Path) -> None:
        """Write the index to disk (JSON, UTF-8, ensure_ascii=False is fine at this size)."""
        raise NotImplementedError("TODO: save")

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        raise NotImplementedError("TODO: load")
