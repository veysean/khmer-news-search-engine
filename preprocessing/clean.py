"""Build data/processed/corpus_v1.jsonl from the 4 raw crawl files.

    python -m preprocessing.clean

The raw files are read one after another (never merged into a new file, never modified). For each record:
  1. validate the original record (schema.validate); invalid records are dropped and reported, never fixed
  2. normalize: title -> normalize(), author -> normalize_author(), body -> clean_body() as body_clean
  3. (minimum body length: not applied yet)
  4. remove exact duplicates across all sources (config["exact_dup"]): same url, or same content key.
     The first record read is kept, so the result follows the file order in SOURCE_SITES.
  5. keep only CORPUS_FIELDS and write one unified corpus

Tokenization and stop-word removal are NOT done here: indexing and queries use preprocessing.tokenization.analyze().
"""

import argparse
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from common.constants import SOURCE_SITES
from common.jsonl import read_jsonl, write_jsonl
from common.paths import CORPUS_PATH, raw_path
from crawler.core.utils import normalize_url
from preprocessing.config import load_config
from preprocessing.normalize import normalize, normalize_author
from schema.validate import validate_record

# Fields of a corpus_v1 record, in this order. Text fields hold the normalized text only; category is excluded.
CORPUS_FIELDS: tuple[str, ...] = ("doc_id", "url", "source_site", "title", "body_clean", "author", "published_date")


def clean_body(body: str, config: dict | None = None) -> str:
    """Normalized article text, paragraphs separated by \\n, NOT tokenized.

    TODO: remove boilerplate lines (share buttons, "read more", photo credits...) once the team agrees on them.
    """
    return normalize(body, config)


def iter_raw_records(raw_paths: Iterable[Path]) -> Iterator[dict]:
    """Every record of every raw file, file by file, unchanged."""
    for path in raw_paths:
        yield from read_jsonl(path)


def normalize_record(record: dict, config: dict | None = None) -> dict:
    """A new dict with the normalized title, author and body_clean; `record` is not modified."""
    return {
        **record,
        "title": normalize(record["title"], config),
        "author": normalize_author(record.get("author"), config),
        "body_clean": clean_body(record["body"], config),
    }


def content_key(doc: dict, settings: dict) -> tuple[str, ...]:
    """The values compared for exact duplicates (config["exact_dup"]["fields"]), optionally without whitespace."""
    values = tuple(doc[field] or "" for field in settings["fields"])
    if settings.get("ignore_whitespace", False):
        values = tuple("".join(v.split()) for v in values)
    return values


def build_corpus(raw_paths: list[Path], out_path: Path, config: dict | None = None) -> dict:
    """Read raw files, validate, normalize, remove exact duplicates, write out_path.

    Returns stats for the data log: counts read / invalid / duplicates / written, written per source_site,
    and the lists of invalid and duplicate records.
    """
    config = load_config() if config is None else config
    settings = config["exact_dup"]

    stats: dict = {"read": 0, "invalid": [], "duplicates": []}
    seen_url: dict[str, str] = {}
    seen_content: dict[tuple[str, ...], str] = {}
    corpus = []

    for record in iter_raw_records(raw_paths):
        stats["read"] += 1
        errors = validate_record(record)
        if errors:
            doc_id = record.get("doc_id") if isinstance(record, dict) else None
            stats["invalid"].append({"doc_id": doc_id, "errors": errors})
            continue

        doc = normalize_record(record, config)
        # TODO (agreed, not applied yet): drop the record if len(doc["body_clean"]) < 200

        url = normalize_url(doc["url"]) or doc["url"]
        key = content_key(doc, settings)
        if url in seen_url:
            stats["duplicates"].append({"doc_id": doc["doc_id"], "duplicate_of": seen_url[url], "reason": "url"})
            continue
        if key in seen_content:
            stats["duplicates"].append(
                {"doc_id": doc["doc_id"], "duplicate_of": seen_content[key], "reason": "content"}
            )
            continue
        seen_url[url] = doc["doc_id"]
        seen_content[key] = doc["doc_id"]
        corpus.append({field: doc[field] for field in CORPUS_FIELDS})

    stats["written"] = write_jsonl(out_path, corpus)
    stats["written_by_source"] = dict(Counter(doc["source_site"] for doc in corpus))
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the cleaned corpus.")
    parser.add_argument("--raw", nargs="+", type=Path, default=[raw_path(s) for s in SOURCE_SITES])
    parser.add_argument("--out", type=Path, default=CORPUS_PATH)
    args = parser.parse_args(argv)
    stats = build_corpus(args.raw, args.out)

    print(
        f"read {stats['read']}, invalid {len(stats['invalid'])}, duplicates {len(stats['duplicates'])}, "
        f"written {stats['written']} -> {args.out}"
    )
    print(f"written per source: {stats['written_by_source']}")
    for bad in stats["invalid"]:
        print(f"INVALID   {bad['doc_id']}: {'; '.join(bad['errors'])}")
    for dup in stats["duplicates"]:
        print(f"DUPLICATE {dup['doc_id']} = {dup['duplicate_of']} ({dup['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
