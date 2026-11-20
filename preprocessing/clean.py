"""Build data/processed/corpus_v1.jsonl from the 4 raw crawl files.

    python -m preprocessing.clean

Each output record = the 11 raw fields + 2 new fields:
    body_clean      normalized readable text (normalize(), boilerplate lines removed, NOT tokenized)
    near_dup_group  id shared by near-duplicate articles (preprocessing.dedup), or None if unique
Invalid raw records (schema.validate) are dropped and reported, never silently fixed.
"""

import argparse
import sys
from pathlib import Path

from common.constants import SOURCE_SITES
from common.paths import CORPUS_PATH, raw_path


def clean_body(body: str) -> str:
    """normalize() the text and remove boilerplate lines (share buttons, "read more", photo credits...).

    Keep paragraphs separated by \\n. Decide the boilerplate rules after looking at the 10-article tests.
    """
    raise NotImplementedError("TODO: body cleaning")


def build_corpus(raw_paths: list[Path], out_path: Path) -> dict:
    """Read raw files, validate, add body_clean / near_dup_group, write out_path.

    Returns simple stats (counts per source_site and per category, dropped records) for data_log.md.
    """
    raise NotImplementedError("TODO: corpus build")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the cleaned corpus.")
    parser.add_argument("--raw", nargs="+", type=Path, default=[raw_path(s) for s in SOURCE_SITES])
    parser.add_argument("--out", type=Path, default=CORPUS_PATH)
    args = parser.parse_args(argv)
    print(build_corpus(args.raw, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
