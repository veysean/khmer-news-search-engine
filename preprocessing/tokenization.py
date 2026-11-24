"""khmer-nltk tokenizer and analyze(), used for both documents and queries.

    analyze(text)  # normalize -> khmer-nltk word_tokenize -> drop punctuation -> drop stop words
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path

from common.paths import ROOT
from preprocessing.config import load_config, load_stopwords
from preprocessing.normalize import normalize

TOKENIZER_NAMES = ("khmernltk",)
STEP_NAMES = ("tokens", "no_punct", "no_stopwords")


def khmernltk_tokenize(text: str) -> list[str]:
    """khmer-nltk word_tokenize, without whitespace tokens.

    Newlines become spaces first: khmer-nltk deletes "\\n", which would glue words ("cup\\nfifa" -> "cupfifa").
    """
    from khmernltk import word_tokenize

    text = " ".join(text.split("\n"))
    if not text.strip():
        return []
    return [token for token in word_tokenize(text) if token.strip()]


def get_tokenizer(name: str) -> Callable[[str], list[str]]:
    tokenizers = {"khmernltk": khmernltk_tokenize}
    if name not in tokenizers:
        raise ValueError(f"unknown tokenizer {name!r}, expected one of {TOKENIZER_NAMES}")
    return tokenizers[name]


def _config(config: dict | None) -> dict:
    return load_config() if config is None else config


def is_punctuation(token: str, config: dict | None = None) -> bool:
    """True if every character of the token is in config["punctuation"] (or is whitespace)."""
    punctuation = _config(config)["punctuation"]
    return all(ch in punctuation or ch.isspace() for ch in token)


def strip_punctuation(token: str, config: dict | None = None) -> str:
    """Remove punctuation from both ends of a token ("2026។" -> "2026"); inner punctuation is kept."""
    return token.strip(_config(config)["punctuation"]).strip()


@cache
def _stopwords_from(paths: tuple[str, ...]) -> frozenset[str]:
    return frozenset().union(*(load_stopwords(Path(p)) for p in paths))


def stopwords(config: dict | None = None) -> frozenset[str]:
    """Khmer and English stop words (config["stopwords_file"], config["stopwords_en_file"])."""
    config = _config(config)
    keys = ("stopwords_file", "stopwords_en_file")
    return _stopwords_from(tuple(str(ROOT / config[key]) for key in keys if config.get(key)))


def filter_tokens(tokens: list[str], config: dict | None = None) -> dict[str, list[str]]:
    """Tokens after each step in STEP_NAMES; a step switched off in the config keeps the previous tokens."""
    config = _config(config)

    no_punct = tokens
    if config.get("remove_punctuation", False):
        no_punct = [t for t in (strip_punctuation(token, config) for token in tokens) if t]

    no_stopwords = no_punct
    if config.get("remove_stopwords", False):
        stop = stopwords(config)
        no_stopwords = [token for token in no_punct if token not in stop]

    return {"tokens": tokens, "no_punct": no_punct, "no_stopwords": no_stopwords}


def analyze_steps(text: str, tokenizer: str = "khmernltk", config: dict | None = None) -> dict[str, list[str]]:
    """normalize + tokenize, then filter_tokens()."""
    config = _config(config)
    return filter_tokens(get_tokenizer(tokenizer)(normalize(text, config)), config)


def analyze(text: str, tokenizer: str = "khmernltk", config: dict | None = None) -> list[str]:
    """normalize -> tokenize -> drop punctuation -> drop stop words (per config switches)."""
    return analyze_steps(text, tokenizer, config)["no_stopwords"]
