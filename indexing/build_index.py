"""Build one inverted index per tokenization from the cleaned corpus.

    python -m indexing.build_index                  # both tokenizers
    python -m indexing.build_index --tokenizer whitespace

Writes data/index/<tokenizer>.json (gitignored; rebuild whenever the corpus changes).
Documents are indexed from title + "\\n" + body_clean.
"""

import argparse
import sys
from pathlib import Path

from common.jsonl import read_jsonl
from common.paths import CORPUS_PATH, INDEX_DIR
from indexing.inverted_index import InvertedIndex
from preprocessing.tokenization import TOKENIZER_NAMES, analyze


def document_text(record: dict) -> str:
    return f"{record['title']}\n{record['body_clean']}"


def index_path(tokenizer: str) -> Path:
    return INDEX_DIR / f"{tokenizer}.json"


def build(corpus_path: Path, tokenizer: str) -> InvertedIndex:
    docs = {r["doc_id"]: analyze(document_text(r), tokenizer) for r in read_jsonl(corpus_path)}
    return InvertedIndex.build(docs, tokenizer=tokenizer)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build inverted indexes.")
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--tokenizer", choices=TOKENIZER_NAMES, nargs="+", default=list(TOKENIZER_NAMES))
    args = parser.parse_args(argv)
    for tokenizer in args.tokenizer:
        index = build(args.corpus, tokenizer)
        index.save(index_path(tokenizer))
        print(f"{tokenizer}: {index.num_docs} docs, {len(index.vocabulary())} terms -> {index_path(tokenizer)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
