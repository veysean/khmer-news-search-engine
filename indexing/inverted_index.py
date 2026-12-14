"""Own positional inverted index: term -> df + postings (doc_id, tf, positions), plus document lengths.

Build one index per tokenization (see indexing/build_index.py). TF-IDF, BM25 and Boolean search
all read from this class, so keep the public methods below stable.
Specified by tests/test_index.py.
"""

import bisect
import json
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

        # Prevent duplicate document IDs
        if doc_id in self._doc_len:
            raise ValueError(f"Document already exists: {doc_id}")

        # Store the document length
        self._doc_len[doc_id] = len(tokens)

        # Collect each term's positions
        term_positions: dict[str, list[int]] = {}

        for position, term in enumerate(tokens):
            if term not in term_positions:
                term_positions[term] = []

            term_positions[term].append(position)

        # Create a Posting for each term
        for term, positions in term_positions.items():
            posting = Posting(
                doc_id=doc_id,
                tf=len(positions),
                positions=tuple(positions),
            )

            # Keep postings sorted by doc_id without re-sorting the whole list:
            # append when doc_ids arrive in order (the usual case), otherwise insert in place.
            lst = self._postings.setdefault(term, [])
            if not lst or lst[-1].doc_id < doc_id:
                lst.append(posting)
            else:
                bisect.insort(lst, posting, key=lambda p: p.doc_id)

    def postings(self, term: str) -> list[Posting]:
        """Postings of `term` sorted by doc_id; [] for unknown terms.

        Returns a copy, so callers may modify the list without changing the index.
        """
        return list(self._postings.get(term, ()))

    def df(self, term: str) -> int:
        """Number of documents containing `term`."""
        return len(self._postings.get(term, ()))

    def doc_len(self, doc_id: str) -> int:
        """Number of tokens in `doc_id`; 0 for unknown doc_ids."""
        return self._doc_len.get(doc_id, 0)

    @property
    def doc_ids(self) -> list[str]:
        """All indexed doc_ids, sorted."""
        return sorted(self._doc_len)

    @property
    def num_docs(self) -> int:
        """Total number of documents in the index."""
        return len(self._doc_len)

    @property
    def avgdl(self) -> float:
        """Average document length in tokens (0.0 for an empty index)."""
        if not self._doc_len:
            return 0.0
        return sum(self._doc_len.values()) / self.num_docs

    def vocabulary(self) -> list[str]:
        """All terms, sorted."""
        return sorted(self._postings)

    def save(self, path: str | Path) -> None:
        """Save the index as JSON (UTF-8)."""
        data = {
            "tokenizer": self.tokenizer,
            "doc_len": self._doc_len,
            "postings": {
                term: [
                    {
                        "doc_id": posting.doc_id,
                        "tf": posting.tf,
                        "positions": list(posting.positions),
                    }
                    for posting in postings
                ]
                for term, postings in self._postings.items()
            },
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        """Load an index from a JSON file."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        index = cls(tokenizer=data["tokenizer"])

        index._doc_len = data["doc_len"]

        for term, postings_data in data["postings"].items():
            index._postings[term] = [
                Posting(
                    doc_id=posting["doc_id"],
                    tf=posting["tf"],
                    positions=tuple(posting["positions"]),
                )
                for posting in postings_data
            ]

        return index
