"""Boolean search over the inverted index: AND / OR / NOT / parentheses.

Grammar (operators are uppercase; precedence NOT > AND > OR; adjacent terms = implicit AND):
    expr   := and_expr ("OR" and_expr)*
    and_expr := not_expr (["AND"] not_expr)*
    not_expr := "NOT" not_expr | "(" expr ")" | TERM
NOT is relative to all indexed documents. Malformed queries raise ValueError.
Each TERM goes through the same analyzer as the documents; if one TERM becomes several tokens,
AND them together. Evaluate with set P/R/F1 (evaluation.metrics.set_*), not ranked metrics.
Specified by tests/test_boolean.py.
"""

import re
from collections.abc import Callable

from indexing.inverted_index import InvertedIndex

OPERATORS = ("AND", "OR", "NOT", "(", ")")

# Parentheses are tokens on their own; everything else is split on whitespace.
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")


def tokenize_query(query: str) -> list[str]:
    """Split a query into operators, parentheses and terms, e.g. "(a OR b)" -> ["(", "a", "OR", "b", ")"]."""
    return _TOKEN_RE.findall(query)


# --- Set operations by merging sorted doc_id lists (postings are sorted by doc_id) ---


def _intersect(a: list[str], b: list[str]) -> list[str]:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def _union(a: list[str], b: list[str]) -> list[str]:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def _difference(a: list[str], b: list[str]) -> list[str]:
    """Docs in `a` but not in `b`."""
    i = j = 0
    out = []
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


class _Parser:
    """Recursive-descent parser that evaluates while it parses (see grammar in the module docstring)."""

    def __init__(self, tokens: list[str], index: InvertedIndex, analyze: Callable[[str], list[str]]):
        self.tokens = tokens
        self.pos = 0
        self.index = index
        self.analyze = analyze
        self.all_docs = index.doc_ids  # sorted

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected end of query")
        self.pos += 1
        return token

    def parse(self) -> list[str]:
        if not self.tokens:
            raise ValueError("empty query")
        result = self._expr()
        if self._peek() is not None:
            raise ValueError(f"unexpected {self._peek()!r} at position {self.pos}")
        return result

    def _expr(self) -> list[str]:
        result = self._and_expr()
        while self._peek() == "OR":
            self._next()
            result = _union(result, self._and_expr())
        return result

    def _and_expr(self) -> list[str]:
        result = self._not_expr()
        while True:
            token = self._peek()
            if token == "AND":
                self._next()
            elif token is None or token in ("OR", ")"):
                return result
            # else: implicit AND (next token starts another operand)
            result = _intersect(result, self._not_expr())

    def _not_expr(self) -> list[str]:
        token = self._next()
        if token == "NOT":
            return _difference(self.all_docs, self._not_expr())
        if token == "(":
            result = self._expr()
            if self._next() != ")":
                raise ValueError("missing ')'")
            return result
        if token in ("AND", "OR", ")"):
            raise ValueError(f"unexpected {token!r} at position {self.pos - 1}")
        return self._term(token)

    def _term(self, raw: str) -> list[str]:
        tokens = self.analyze(raw)
        if not tokens:
            # The term is only a stop word or punctuation: it does not constrain the result.
            return self.all_docs
        result = [p.doc_id for p in self.index.postings(tokens[0])]
        for token in tokens[1:]:
            result = _intersect(result, [p.doc_id for p in self.index.postings(token)])
        return result


def boolean_search(
    index: InvertedIndex,
    query: str,
    analyze: Callable[[str], list[str]] | None = None,
) -> set[str]:
    """Return the set of matching doc_ids. `analyze` maps a raw term to index tokens (default: [term])."""
    analyze = analyze or (lambda term: [term])
    return set(_Parser(tokenize_query(query), index, analyze).parse())
