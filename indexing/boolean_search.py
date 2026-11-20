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

from collections.abc import Callable

from indexing.inverted_index import InvertedIndex

OPERATORS = ("AND", "OR", "NOT", "(", ")")


def tokenize_query(query: str) -> list[str]:
    """Split a query into operators, parentheses and terms, e.g. "(a OR b)" -> ["(", "a", "OR", "b", ")"]."""
    raise NotImplementedError("TODO: query tokenizer")


def boolean_search(
    index: InvertedIndex,
    query: str,
    analyze: Callable[[str], list[str]] | None = None,
) -> set[str]:
    """Return the set of matching doc_ids. `analyze` maps a raw term to index tokens (default: [term])."""
    raise NotImplementedError("TODO: parser + evaluation")
