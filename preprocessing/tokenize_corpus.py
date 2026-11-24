"""Tokenize corpus_v1 with khmer-nltk; save the tokens with and without stop words.

    python -m preprocessing.tokenize_corpus

    data/processed/corpus_v1_tokens.jsonl          normalized, tokenized, punctuation removed
    data/processed/corpus_v1_tokens_nostop.jsonl   same, stop words removed (= analyze())
"""

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

from common.jsonl import read_jsonl, write_jsonl
from common.paths import CORPUS_PATH, PROCESSED_DIR
from indexing.build_index import document_text
from preprocessing.config import load_config
from preprocessing.tokenization import STEP_NAMES, analyze_steps

TOKENS_PATH = PROCESSED_DIR / "corpus_v1_tokens.jsonl"
TOKENS_NOSTOP_PATH = PROCESSED_DIR / "corpus_v1_tokens_nostop.jsonl"
METADATA_FIELDS: tuple[str, ...] = ("doc_id", "url", "source_site", "title", "author", "published_date")


def tokenize_records(
    records: Iterable[dict], config: dict | None = None
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """(records with tokens, records without stop words, {step: total tokens})."""
    config = load_config() if config is None else config
    with_stop: list[dict] = []
    without_stop: list[dict] = []
    totals = dict.fromkeys(STEP_NAMES, 0)
    for record in records:
        steps = analyze_steps(document_text(record), config=config)
        for step, tokens in steps.items():
            totals[step] += len(tokens)
        metadata = {field: record.get(field) for field in METADATA_FIELDS}
        with_stop.append({**metadata, "tokens": steps["no_punct"]})
        without_stop.append({**metadata, "tokens": steps["no_stopwords"]})
    return with_stop, without_stop, totals


def tokenize_corpus(
    corpus_path: Path = CORPUS_PATH,
    tokens_path: Path = TOKENS_PATH,
    nostop_path: Path = TOKENS_NOSTOP_PATH,
    config: dict | None = None,
) -> dict[str, int]:
    """Write both token files. Returns {step: total token count}."""
    with_stop, without_stop, totals = tokenize_records(read_jsonl(corpus_path), config)
    write_jsonl(tokens_path, with_stop)
    write_jsonl(nostop_path, without_stop)
    return totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tokenize the corpus; save tokens with and without stop words.")
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--tokens", type=Path, default=TOKENS_PATH)
    parser.add_argument("--nostop", type=Path, default=TOKENS_NOSTOP_PATH)
    args = parser.parse_args(argv)

    totals = tokenize_corpus(args.corpus, args.tokens, args.nostop)
    print(" -> ".join(f"{step} {n:,}" for step, n in totals.items()) + " tokens")
    print(f"tokens -> {args.tokens}")
    print(f"tokens without stop words -> {args.nostop}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
