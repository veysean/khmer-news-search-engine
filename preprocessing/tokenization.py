"""The two tokenizations compared in the project, and the full analyzer used for indexing and queries.

    analyze(text, "whitespace")  # normalize -> split on whitespace -> drop punctuation/stop words
    analyze(text, "khmernltk")   # normalize -> khmer-nltk word_tokenize -> drop punctuation/stop words

Documents and queries MUST go through the same analyze() call, or nothing will match.
(Named tokenization.py, not tokenize.py, so it never shadows Python's stdlib `tokenize`.)
Specified by tests/test_preprocessing.py.
"""

from collections.abc import Callable

TOKENIZER_NAMES = ("whitespace", "khmernltk")


def whitespace_tokenize(text: str) -> list[str]:
    """Split on any run of whitespace."""
    raise NotImplementedError("TODO: whitespace tokenizer")


def khmernltk_tokenize(text: str) -> list[str]:
    """khmer-nltk word_tokenize (version pinned in requirements.txt), without whitespace tokens.

    Import khmernltk inside this function: it is slow to load and CI never calls it.
    """
    raise NotImplementedError("TODO: from khmernltk import word_tokenize")


def get_tokenizer(name: str) -> Callable[[str], list[str]]:
    tokenizers = {"whitespace": whitespace_tokenize, "khmernltk": khmernltk_tokenize}
    if name not in tokenizers:
        raise ValueError(f"unknown tokenizer {name!r}, expected one of {TOKENIZER_NAMES}")
    return tokenizers[name]


def is_punctuation(token: str, config: dict | None = None) -> bool:
    """True if every character of the token is in config["punctuation"] (or is whitespace)."""
    raise NotImplementedError("TODO: punctuation check")


def analyze(text: str, tokenizer: str, config: dict | None = None) -> list[str]:
    """normalize -> tokenize -> drop punctuation tokens -> drop stop words (per config switches).

    Use preprocessing.config.load_config() / load_stopwords() when `config` is None.
    """
    raise NotImplementedError("TODO: full analyzer pipeline")
