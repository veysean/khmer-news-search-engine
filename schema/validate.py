"""Validate crawled records against schema/article_schema.json plus rules JSON Schema can't express.

Usage:
    python -m schema.validate data/raw/test/test_cen.jsonl [more.jsonl ...]

Exit code is 1 if any record is invalid. Only depends on jsonschema (CI's schema job is tiny).
"""

import argparse
import json
import sys
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator

from common.constants import SITE_INFO

SCHEMA_PATH = Path(__file__).resolve().parent / "article_schema.json"


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _same_site(url: str, domain: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host == domain or host.endswith("." + domain)


def validate_record(record: object) -> list[str]:
    """Return a list of human-readable errors (empty list = valid)."""
    if not isinstance(record, dict):
        return [f"record must be a JSON object, got {type(record).__name__}"]

    errors = [
        f"{'/'.join(map(str, e.absolute_path)) or '<record>'}: {e.message}"
        for e in sorted(_validator().iter_errors(record), key=lambda e: list(e.absolute_path))
    ]

    published = record.get("published_date")
    if isinstance(published, str):
        try:
            date.fromisoformat(published)
        except ValueError:
            errors.append(f"published_date: {published!r} is not a real calendar date")

    crawled_at = record.get("crawled_at")
    if isinstance(crawled_at, str):
        try:
            if datetime.fromisoformat(crawled_at.replace("Z", "+00:00")).tzinfo is None:
                errors.append("crawled_at: must include a timezone")
        except ValueError:
            errors.append(f"crawled_at: {crawled_at!r} is not ISO 8601")

    for field in ("title", "body", "author"):
        value = record.get(field)
        if isinstance(value, str) and not value.strip():
            errors.append(f"{field}: whitespace-only string; use null for missing values")

    site = SITE_INFO.get(record.get("source_site"))  # type: ignore[arg-type]
    if site:
        url = record.get("url")
        if isinstance(url, str) and not _same_site(url, site["domain"]):
            errors.append(f"url: {url!r} is not on {site['domain']}")
        outlinks = record.get("outlinks")
        if isinstance(outlinks, list):
            foreign = [u for u in outlinks if isinstance(u, str) and not _same_site(u, site["domain"])]
            if foreign:
                errors.append(f"outlinks: {len(foreign)} link(s) not on {site['domain']}: {foreign[:3]}")
            if isinstance(url, str) and url in outlinks:
                errors.append("outlinks: must not contain the article's own url")

    return errors


def validate_file(path: str | Path) -> list[str]:
    """Validate every line of a JSONL file. Also checks doc_id uniqueness within the file."""
    errors: list[str] = []
    seen: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"line {lineno}: invalid JSON ({e})")
                continue
            errors.extend(f"line {lineno}: {msg}" for msg in validate_record(record))
            doc_id = record.get("doc_id") if isinstance(record, dict) else None
            if isinstance(doc_id, str):
                if doc_id in seen:
                    errors.append(f"line {lineno}: duplicate doc_id {doc_id} (first on line {seen[doc_id]})")
                seen.setdefault(doc_id, lineno)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)

    bad = 0
    for path in args.files:
        errors = validate_file(path)
        status = "OK" if not errors else f"{len(errors)} error(s)"
        print(f"{path}: {status}")
        for msg in errors[:50]:
            print(f"  {msg}")
        bad += bool(errors)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
