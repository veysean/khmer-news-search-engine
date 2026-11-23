"""Exploratory data analysis of the raw crawl files (measurement only).

    python -m preprocessing.eda                                  # 4 default files -> docs/data_log/raw_eda.md
    python -m preprocessing.eda --raw a.jsonl b.jsonl --out report.md

The raw files are only read. Their records are combined logically (itertools.chain), never merged into a new
file, and never cleaned, normalized, deduplicated or repaired.

Three layers:
    loading    iter_raw_records()          stream the raw records unchanged
    analysis   *_stats(), analyze_raw_data()  return plain dicts ("overall" + "by_source" where useful)
    rendering  render_markdown_report()    format those dicts as Markdown; computes nothing new

Text lengths are Python len(), i.e. Unicode code points, not the grapheme clusters a reader sees.
"""

import argparse
import itertools
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from common.constants import RAW_FIELDS, SOURCE_SITES
from common.jsonl import read_jsonl
from common.paths import ROOT, raw_path
from crawler.core.utils import normalize_url
from preprocessing.config import load_config
from schema.validate import validate_record

REPORT_PATH = ROOT / "docs" / "data_log" / "raw_eda.md"
MISSING_SOURCE = "<missing>"

# Invisible characters (and the no-break space) that make identical-looking text differ.
INVISIBLE_CHARS: dict[str, tuple[str, str]] = {
    "\u200b": ("ZWSP", "Zero-width space"),
    "\u200c": ("ZWNJ", "Zero-width non-joiner"),
    "\u200d": ("ZWJ", "Zero-width joiner"),
    "\u2060": ("WJ", "Word joiner"),
    "\ufeff": ("BOM", "Byte order mark"),
    "\u200e": ("LRM", "Left-to-right mark"),
    "\u200f": ("RLM", "Right-to-left mark"),
    "\u00a0": ("NBSP", "No-break space"),
}
KHMER_RE = re.compile("[ក-៿᧠-᧿]")  # Khmer + Khmer Symbols blocks
LATIN_RE = re.compile("[A-Za-zÀ-ɏ]")  # Latin letters, including accented ones
KHMER_DIGIT_RE = re.compile("[០-៩]")
REPEATED_SPACES_RE = re.compile("  +")  # two or more U+0020
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")  # the schema's published_date format
RAW_FILE_RE = re.compile(r"^raw_(.+)\.jsonl$")

BODY_BINS: tuple[tuple[int, int | None], ...] = ((0, 200), (200, 500), (500, 1000), (1000, 2000), (2000, None))
SCRIPT_CLASSES = ("khmer_only", "khmer_and_latin", "latin_only", "neither")
DUPLICATE_EXAMPLES = 3  # duplicate groups shown per key
REPEATED_MIN_ARTICLES = 5  # a paragraph is "repeated" if it occurs in this many articles
REPEATED_EXAMPLES = 5


class RawDataError(ValueError):
    """A raw file is missing or contains a line that is not a JSON object."""


# --------------------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------------------


def default_raw_paths() -> list[Path]:
    """data/raw/raw_<site>.jsonl for every site in common.constants.SOURCE_SITES."""
    return [raw_path(site) for site in SOURCE_SITES]


def _iter_file(path: Path, file_stats: dict[str, dict] | None) -> Iterator[dict]:
    match = RAW_FILE_RE.match(path.name)
    expected_site = match[1] if match else None
    entry = {"records": 0, "source_mismatch": 0}
    if file_stats is not None:
        file_stats[str(path)] = entry
    try:
        for record in read_jsonl(path):
            if not isinstance(record, dict):
                raise RawDataError(f"{path}: record {entry['records'] + 1} is not a JSON object")
            entry["records"] += 1
            entry["source_mismatch"] += expected_site is not None and record.get("source_site") != expected_site
            yield record
    except json.JSONDecodeError as e:
        raise RawDataError(f"{path}: invalid JSON after {entry['records']} valid record(s): {e.msg}") from e


def iter_raw_records(
    raw_paths: Sequence[str | Path] | None = None, file_stats: dict[str, dict] | None = None
) -> Iterator[dict]:
    """Stream the records of several raw JSONL files one after another (default: the four site files).

    Records are yielded unchanged. Missing files are reported before anything is read; invalid JSON raises
    RawDataError naming the file. If `file_stats` is given it is filled, per path, with the number of records
    read and of records whose source_site differs from the site in the file name.
    """
    paths = [Path(p) for p in (default_raw_paths() if raw_paths is None else raw_paths)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise RawDataError("raw file(s) not found: " + ", ".join(missing))
    return itertools.chain.from_iterable(_iter_file(p, file_stats) for p in paths)


def describe_files(paths: Sequence[str | Path], file_stats: dict[str, dict]) -> list[dict]:
    """Name, size and record count of each input file."""
    rows = []
    for p in map(Path, paths):
        counts = file_stats.get(str(p), {"records": 0, "source_mismatch": 0})
        rows.append({"name": p.name, "bytes": p.stat().st_size, **counts})
    return rows


# --------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------


def source_of(record: dict) -> str:
    """The record's source_site, or MISSING_SOURCE if it is absent, null or empty."""
    site = record.get("source_site")
    return site if isinstance(site, str) and site else MISSING_SOURCE


def _ordered_sources(sources: Iterable[str]) -> list[str]:
    present = set(sources)
    return [s for s in SOURCE_SITES if s in present] + sorted(present - set(SOURCE_SITES))


def group_by_source(records: Iterable[dict]) -> dict[str, list[dict]]:
    """Records grouped by source_site: known sites in SOURCE_SITES order, then other values sorted."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[source_of(r)].append(r)
    return {s: groups[s] for s in _ordered_sources(groups)}


def _per_source(records: list[dict], profile: Callable[[list[dict]], dict]) -> dict:
    """Apply `profile` to all records and to each source's records."""
    return {"overall": profile(records), "by_source": {s: profile(rs) for s, rs in group_by_source(records).items()}}


def _pct(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


def _summary(values: Sequence[int]) -> dict:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "median": float(statistics.median(values)),
    }


def _bin_label(lo: int, hi: int | None) -> str:
    if hi is None:
        return f"{lo:,}+"
    return f"<{hi:,}" if lo == 0 else f"{lo:,}-{hi - 1:,}"


def _bins(values: Iterable[int], bins: Sequence[tuple[int, int | None]]) -> dict[str, int]:
    counts = dict.fromkeys((_bin_label(lo, hi) for lo, hi in bins), 0)
    for v in values:
        lo, hi = next(b for b in bins if v >= b[0] and (b[1] is None or v < b[1]))
        counts[_bin_label(lo, hi)] += 1
    return counts


def _text(record: dict, field: str) -> str:
    value = record.get(field)
    return value if isinstance(value, str) else ""


def _is_blank(text: str) -> bool:
    """True if the text has no visible character (only whitespace and INVISIBLE_CHARS)."""
    return all(ch.isspace() or ch in INVISIBLE_CHARS for ch in text)


# --------------------------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------------------------


def overview_stats(records: list[dict]) -> dict:
    """Total, per-source counts and shares, and records with an unexpected or missing source_site."""
    counts = Counter(source_of(r) for r in records)
    total = len(records)
    unexpected = {s: counts[s] for s in sorted(counts) if s not in SOURCE_SITES}
    return {
        "total": total,
        "by_source": {s: {"count": counts[s], "pct": _pct(counts[s], total)} for s in _ordered_sources(counts)},
        "unexpected_or_missing_source": sum(unexpected.values()),
        "unexpected_values": unexpected,
    }


def _field_missing(records: list[dict], field: str) -> dict:
    absent = null = empty_string = whitespace_only = empty_list = 0
    for r in records:
        if field not in r:
            absent += 1
            continue
        value = r[field]
        if value is None:
            null += 1
        elif isinstance(value, str) and value == "":
            empty_string += 1
        elif isinstance(value, str) and not value.strip():
            whitespace_only += 1
        elif isinstance(value, list) and not value:
            empty_list += 1
    missing = absent + null + empty_string + whitespace_only
    return {
        "absent_key": absent,
        "null": null,
        "empty_string": empty_string,
        "whitespace_only": whitespace_only,
        "empty_list": empty_list,
        "missing": missing,
        "missing_pct": _pct(missing, len(records)),
    }


def missing_value_stats(records: list[dict]) -> dict:
    """Per raw field: absent key, null, "", whitespace-only and [] counts.

    `missing` = absent + null + "" + whitespace-only. An empty list (outlinks == []) is counted separately and
    is NOT missing: a page without same-site links is not a data error.
    """
    return _per_source(records, lambda rs: {f: _field_missing(rs, f) for f in RAW_FIELDS})


def validation_stats(records: list[dict]) -> dict:
    """Run schema.validate.validate_record on every record. Nothing is repaired or dropped."""
    by_field: Counter = Counter()
    examples: dict[str, str] = {}
    by_source: dict[str, dict] = defaultdict(lambda: {"records": 0, "invalid": 0})
    for r in records:
        errors = validate_record(r)
        src = by_source[source_of(r)]
        src["records"] += 1
        src["invalid"] += bool(errors)
        for msg in errors:
            field = msg.split(":", 1)[0]
            by_field[field] += 1
            examples.setdefault(field, f"{r.get('doc_id')}: {msg}")
    invalid = sum(s["invalid"] for s in by_source.values())
    return {
        "records": len(records),
        "valid": len(records) - invalid,
        "invalid": invalid,
        "errors_by_field": {f: {"count": by_field[f], "example": examples[f]} for f in sorted(by_field)},
        "by_source": {s: by_source[s] for s in _ordered_sources(by_source)},
    }


def _string_key(field: str) -> Callable[[dict], Hashable | None]:
    def key(record: dict) -> str | None:
        value = record.get(field)
        return value if isinstance(value, str) and value else None

    return key


def _normalized_url_key(record: dict) -> str | None:
    url = record.get("url")
    return normalize_url(url) if isinstance(url, str) and url else None


def _title_body_key(record: dict) -> tuple[str, str] | None:
    title, body = _string_key("title")(record), _string_key("body")(record)
    return (title, body) if title and body else None


# Exact comparisons of raw values. Empty/null values are skipped (they are reported as missing instead).
DUPLICATE_KEYS: dict[str, Callable[[dict], Hashable | None]] = {
    "doc_id": _string_key("doc_id"),
    "url (raw)": _string_key("url"),
    "url (normalize_url)": _normalized_url_key,
    "title": _string_key("title"),
    "body": _string_key("body"),
    "title + body": _title_body_key,
}


def duplicate_groups(records: Iterable[dict], key_fn: Callable[[dict], Hashable | None]) -> dict:
    """Groups of records with an identical key. `excess_records` = records beyond the first of each group,
    i.e. how many an exact deduplication would remove. Nothing is removed here."""
    members: dict[Hashable, list[tuple[str, str]]] = defaultdict(list)
    for r in records:
        key = key_fn(r)
        if key is not None:
            members[key].append((str(r.get("doc_id")), source_of(r)))
    groups = sorted((m for m in members.values() if len(m) > 1), key=lambda m: (-len(m), m[0][0]))
    return {
        "groups": len(groups),
        "excess_records": sum(len(m) - 1 for m in groups),
        "examples": [
            {"doc_ids": [d for d, _ in m], "sources": _ordered_sources(s for _, s in m)}
            for m in groups[:DUPLICATE_EXAMPLES]
        ],
    }


def duplicate_stats(records: list[dict]) -> dict:
    """Exact duplicates for every key in DUPLICATE_KEYS, across all sources."""
    return {name: duplicate_groups(records, key_fn) for name, key_fn in DUPLICATE_KEYS.items()}


def url_host_stats(records: list[dict]) -> dict:
    """Article URL hostnames per source, and sources that use both `www.<host>` and `<host>`.

    Reported only: normalize_url keeps "www.", and no new URL rule is applied.
    """
    hosts: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        url = r.get("url")
        if isinstance(url, str):
            hosts[source_of(r)][(urlsplit(url).hostname or "").lower()] += 1
    www_variants = {}
    for s in _ordered_sources(hosts):
        bare = Counter(h.removeprefix("www.") for h in hosts[s])
        if any(n > 1 for n in bare.values()):
            www_variants[s] = sorted(hosts[s])
    return {
        "by_source": {
            s: dict(sorted(hosts[s].items(), key=lambda kv: (-kv[1], kv[0]))) for s in _ordered_sources(hosts)
        },
        "www_variants": www_variants,
    }


def _length_profile(records: list[dict], field: str, bins: Sequence[tuple[int, int | None]] | None = None) -> dict:
    lengths = [len(v) for v in (r.get(field) for r in records) if isinstance(v, str) and v]
    profile = {**_summary(lengths), "empty_or_null": len(records) - len(lengths)}
    if bins:
        profile["bins"] = _bins(lengths, bins)
    return profile


def length_stats(records: list[dict]) -> dict:
    """Title and body length in code points (len()); body lengths also grouped into BODY_BINS."""
    return {
        "title": _per_source(records, lambda rs: _length_profile(rs, "title")),
        "body": _per_source(records, lambda rs: _length_profile(rs, "body", BODY_BINS)),
    }


def parse_published_date(value: object) -> date | None:
    """A real calendar date in the schema's YYYY-MM-DD format, else None."""
    if not isinstance(value, str) or not DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _date_profile(records: list[dict]) -> dict:
    values = [r.get("published_date") for r in records]
    dates = [d for d in map(parse_published_date, values) if d]
    missing = sum(v is None for v in values)
    return {
        "with_date": len(dates),
        "missing": missing,
        "invalid": len(values) - missing - len(dates),
        "earliest": min(dates).isoformat() if dates else None,
        "latest": max(dates).isoformat() if dates else None,
        "by_year": dict(sorted(Counter(d.year for d in dates).items())),
    }


def date_stats(records: list[dict]) -> dict:
    """published_date coverage and articles per year. No date is inferred."""
    return _per_source(records, _date_profile)


def script_class(text: str) -> str:
    """khmer_only (no Latin letters) | khmer_and_latin | latin_only (no Khmer, likely English) | neither."""
    has_khmer, has_latin = bool(KHMER_RE.search(text)), bool(LATIN_RE.search(text))
    if has_khmer:
        return "khmer_and_latin" if has_latin else "khmer_only"
    return "latin_only" if has_latin else "neither"


def _unicode_profile(records: list[dict]) -> dict:
    invisible = {abbr: {"occurrences": 0, "articles": 0} for abbr, _ in INVISIBLE_CHARS.values()}
    checks: Counter = Counter()
    scripts: Counter = Counter()
    for r in records:
        title, body = _text(r, "title"), _text(r, "body")
        text = f"{title}\n{body}"
        for ch, (abbr, _) in INVISIBLE_CHARS.items():
            n = text.count(ch)
            invisible[abbr]["occurrences"] += n
            invisible[abbr]["articles"] += n > 0
        digits = len(KHMER_DIGIT_RE.findall(text))
        paragraphs = body.split("\n") if body else []
        empty = sum(p == "" for p in paragraphs)
        empty_looking = sum(p != "" and _is_blank(p) for p in paragraphs)
        checks.update(
            {
                "tab_articles": "\t" in text,
                "repeated_space_articles": bool(REPEATED_SPACES_RE.search(text)),
                "title_edge_space_or_invisible": bool(title) and (_is_blank(title[0]) or _is_blank(title[-1])),
                "khmer_digit_articles": digits > 0,
                "khmer_digit_occurrences": digits,
                "not_nfc_articles": not unicodedata.is_normalized("NFC", text),
                "empty_paragraphs": empty,
                "empty_looking_paragraphs": empty_looking,
                "articles_with_blank_paragraphs": empty + empty_looking > 0,
            }
        )
        scripts[script_class(body)] += 1
    return {
        "invisible": invisible,
        "checks": {k: checks[k] for k in UNICODE_CHECKS},
        "body_scripts": {k: scripts[k] for k in SCRIPT_CLASSES},
    }


# Labels of the per-article checks in _unicode_profile, in report order.
UNICODE_CHECKS: dict[str, str] = {
    "tab_articles": "Articles with tab characters",
    "repeated_space_articles": "Articles with two or more consecutive spaces",
    "title_edge_space_or_invisible": "Titles starting/ending with a space or invisible character",
    "khmer_digit_articles": "Articles containing Khmer digits ០-៩",
    "khmer_digit_occurrences": "Khmer digit occurrences",
    "not_nfc_articles": "Articles whose title/body is not already NFC",
    "empty_paragraphs": "Empty paragraphs (`\\n\\n`)",
    "empty_looking_paragraphs": "Empty-looking paragraphs (only spaces/invisible characters)",
    "articles_with_blank_paragraphs": "Bodies with an empty or empty-looking paragraph",
}


def unicode_stats(records: list[dict]) -> dict:
    """Invisible characters, whitespace, Khmer digits, NFC, blank paragraphs and script mix (title + body)."""
    return _per_source(records, _unicode_profile)


def repeated_paragraph_stats(records: list[dict]) -> dict:
    """Body paragraphs occurring in at least REPEATED_MIN_ARTICLES articles (boilerplate candidates)."""
    articles: Counter = Counter()
    sources: dict[str, set[str]] = defaultdict(set)
    for r in records:
        for paragraph in {p.strip() for p in _text(r, "body").split("\n")}:
            if not _is_blank(paragraph):
                articles[paragraph] += 1
                sources[paragraph].add(source_of(r))
    repeated = sorted(((p, n) for p, n in articles.items() if n >= REPEATED_MIN_ARTICLES), key=lambda x: (-x[1], x[0]))
    return {
        "min_articles": REPEATED_MIN_ARTICLES,
        "distinct": len(repeated),
        "top": [
            {"text": p, "articles": n, "sources": _ordered_sources(sources[p])} for p, n in repeated[:REPEATED_EXAMPLES]
        ],
    }


def analyze_raw_data(records: Iterable[dict]) -> dict:
    """Compute every EDA statistic. Records are materialized once (~30 MB) and never changed."""
    records = list(records)
    return {
        "overview": overview_stats(records),
        "missing": missing_value_stats(records),
        "validation": validation_stats(records),
        "duplicates": duplicate_stats(records),
        "url_hosts": url_host_stats(records),
        "lengths": length_stats(records),
        "dates": date_stats(records),
        "unicode": unicode_stats(records),
        "repeated_paragraphs": repeated_paragraph_stats(records),
    }


def zero_width_config_check(config: dict | None = None) -> dict:
    """How many `zero_width.chars` in the preprocessing config are empty strings (they would match nothing)."""
    config = load_config() if config is None else config
    chars = config.get("zero_width", {}).get("chars", [])
    return {"total": len(chars), "empty": sum(c == "" for c in chars)}


# --------------------------------------------------------------------------------------------------------------
# Markdown rendering (formatting only)
# --------------------------------------------------------------------------------------------------------------

_MD_SPECIAL = frozenset("\\`*_|<>[]#")


def _visible(text: str, limit: int | None = None) -> str:
    """Escape Markdown and show invisible characters as \\uXXXX."""
    cut = limit is not None and len(text) > limit
    out = []
    for ch in text[:limit] if cut else text:
        if ch in INVISIBLE_CHARS or unicodedata.category(ch) in ("Cc", "Cf"):
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append("\\" + ch if ch in _MD_SPECIAL else ch)
    return "".join(out) + ("…" if cut else "")


def _fmt(value: object) -> str:
    if value is None:
        return "–"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.1f}"
    return str(value)


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]], align: str | None = None) -> list[str]:
    """Markdown table. `align` has one letter per column, l(eft) or r(ight); default: first left, rest right."""
    align = align or "l" + "r" * (len(headers) - 1)
    lines = ["| " + " | ".join(headers) + " |", "|" + "".join("---:|" if a == "r" else "---|" for a in align)]
    lines += ["| " + " | ".join(_fmt(c) for c in row) + " |" for row in rows]
    return [*lines, ""]


def _scope_table(section: dict, columns: dict[str, Callable[[dict], object]]) -> list[str]:
    """One row for all sources, then one per source; `columns` maps a header to a getter on the profile."""
    scopes = [("**All sources**", section["overall"]), *((f"`{s}`", p) for s, p in section["by_source"].items())]
    return _table(["Scope", *columns], [[name, *(get(p) for get in columns.values())] for name, p in scopes])


def _source_columns(stats_section: dict) -> list[str]:
    return [f"`{s}`" for s in stats_section["by_source"]]


def _render_summary(stats: dict) -> list[str]:
    ov, val, dup = stats["overview"], stats["validation"], stats["duplicates"]
    missing = stats["missing"]["overall"]
    zwsp = stats["unicode"]["overall"]["invisible"]["ZWSP"]
    incomplete = [f"`{f}` {v['missing']:,} ({v['missing_pct']:.1f}%)" for f, v in missing.items() if v["missing"]]
    per_source = ", ".join(f"{s} {v['count']:,}" for s, v in ov["by_source"].items())
    return [
        f"- **Articles:** {ov['total']:,} ({per_source}).",
        f"- **Schema validation:** {val['valid']:,} valid, {val['invalid']:,} invalid.",
        f"- **Missing values:** {', '.join(incomplete) or 'none'}; "
        f"the other {len(missing) - len(incomplete)} raw fields are complete.",
        "- **Exact duplicates (excess records):** "
        + ", ".join(f"{k} {v['excess_records']:,}" for k, v in dup.items())
        + ". Nothing was removed.",
        f"- **U+200B zero-width space:** {zwsp['occurrences']:,} occurrences in {zwsp['articles']:,} articles "
        f"({_pct(zwsp['articles'], ov['total']):.1f}% of all articles).",
        "- All figures describe the **raw** data: nothing has been cleaned, normalized, deduplicated or modified.",
        "",
    ]


def _render_overview(stats: dict) -> list[str]:
    ov = stats["overview"]
    lines = [
        "The raw files are read with `common.jsonl.read_jsonl` and combined logically with `itertools.chain`",
        "(one record = one article). No merged file is written and the raw files are not modified.",
        "",
    ]
    files = {f["name"]: f for f in stats.get("files", [])}
    rows = []
    for s, v in ov["by_source"].items():
        f = files.pop(f"raw_{s}.jsonl", None)
        rows.append(
            [f"`{s}`", f"`{f['name']}`" if f else "–", f["bytes"] / 1e6 if f else None, v["count"], f"{v['pct']:.1f}%"]
        )
    rows += [["–", f"`{name}`", f["bytes"] / 1e6, None, ""] for name, f in files.items()]  # files named otherwise
    total_mb = sum(f["bytes"] for f in stats.get("files", [])) / 1e6 or None
    total = ["**Total**", "", total_mb, ov["total"], "100.0%" if ov["total"] else ""]
    lines += _table(["Source", "File", "Size (MB)", "Articles", "Share"], [*rows, total], align="llrrr")
    mismatch = sum(f["source_mismatch"] for f in stats.get("files", []))
    unexpected = ", ".join(f"{_visible(k)} {v:,}" for k, v in ov["unexpected_values"].items())
    lines += [
        f"- Records with an unexpected or missing `source_site`: {ov['unexpected_or_missing_source']:,}"
        + (f" ({unexpected})." if unexpected else "."),
        f"- Records whose `source_site` differs from their file name: {mismatch:,}.",
        "",
    ]
    return lines


def _render_quality(stats: dict) -> list[str]:
    val, miss = stats["validation"], stats["missing"]
    invalid_by_source = ", ".join(f"{s} {v['invalid']:,}" for s, v in val["by_source"].items())
    lines = [
        f"**Schema validation** (`schema.validate.validate_record`, original 11-field schema): {val['valid']:,} valid, "
        f"{val['invalid']:,} invalid" + (f" (invalid per source: {invalid_by_source})." if val["by_source"] else "."),
        "Invalid records are only reported here, never repaired or removed.",
        "",
    ]
    if val["errors_by_field"]:
        lines += _table(
            ["Field with errors", "Errors", "Example"],
            [[f"`{f}`", e["count"], _visible(e["example"], 120)] for f, e in val["errors_by_field"].items()],
            align="lrl",
        )
    lines += [
        '**Missing values.** *Missing* = key absent, `null`, `""` or whitespace-only. An empty `outlinks` list is',
        "not counted as missing. The last column breaks missing values down by source where there are any.",
        "",
    ]
    rows = []
    for f, v in miss["overall"].items():
        by_source = ", ".join(f"{s} {p[f]['missing']:,}" for s, p in miss["by_source"].items() if p[f]["missing"])
        counts = [v["null"], v["empty_string"], v["whitespace_only"], v["missing"], f"{v['missing_pct']:.1f}%"]
        rows.append([f"`{f}`", *counts, by_source or "–"])
    lines += _table(
        ["Field", "null", '""', "Whitespace-only", "Missing", "Missing %", "By source"], rows, align="lrrrrrl"
    )
    return lines


def _render_duplicates(stats: dict) -> list[str]:
    dup, hosts = stats["duplicates"], stats["url_hosts"]
    lines = [
        "Exact comparison of the **raw** values (no normalization, no similarity measures). *Excess records* = how",
        "many records an exact deduplication would remove. **Nothing was removed.**",
        "",
    ]
    lines += _table(
        ["Key", "Duplicate groups", "Excess records", "Example groups (doc_ids)"],
        [
            [
                k,
                v["groups"],
                v["excess_records"],
                "; ".join(", ".join(f"`{d}`" for d in e["doc_ids"]) for e in v["examples"]) or "–",
            ]
            for k, v in dup.items()
        ],
        align="lrrl",
    )
    if not hosts["www_variants"]:
        return [*lines, "Every source uses a single URL hostname.", ""]
    for s in hosts["www_variants"]:
        counts = ", ".join(f"`{h}` {n:,}" for h, n in hosts["by_source"][s].items())
        lines.append(
            f"- **`{s}` uses both a `www.` and a bare hostname** ({counts}). `normalize_url` keeps `www.`, so they "
            "count as different URLs; no new URL rule is applied here."
        )
    return [*lines, ""]


def _render_lengths(stats: dict) -> list[str]:
    title, body = stats["lengths"]["title"], stats["lengths"]["body"]
    summary = {
        "Empty/null": lambda p: p["empty_or_null"],
        "Min": lambda p: p["min"],
        "Median": lambda p: p["median"],
        "Mean": lambda p: p["mean"],
        "Max": lambda p: p["max"],
    }
    bins = {label: (lambda p, label=label: p["bins"][label]) for label in body["overall"]["bins"]}
    return [
        "Lengths are Python `len()`, which counts **Unicode code points**, not visible characters: the Khmer",
        "cluster `ក្រុ` is one visible unit but 4 code points, and invisible characters such as U+200B count too.",
        "",
        "### Title length",
        "",
        *_scope_table(title, summary),
        "### Body length (with number of bodies per length range)",
        "",
        *_scope_table(body, {**summary, **bins}),
    ]


def _render_dates(stats: dict) -> list[str]:
    dates = stats["dates"]
    years = sorted({y for p in dates["by_source"].values() for y in p["by_year"]})
    lines = ["`published_date` must be a real `YYYY-MM-DD` date. Missing dates are reported, never inferred.", ""]
    lines += _scope_table(
        dates,
        {
            "With date": lambda p: p["with_date"],
            "Missing": lambda p: p["missing"],
            "Invalid": lambda p: p["invalid"],
            "Earliest": lambda p: p["earliest"],
            "Latest": lambda p: p["latest"],
        },
    )
    lines += ["### Articles per year", ""]
    lines += _table(
        ["Year", *_source_columns(dates), "All"],
        [
            [str(y), *(p["by_year"].get(y, 0) for p in dates["by_source"].values()), dates["overall"]["by_year"][y]]
            for y in years
        ],
    )
    return lines


def _render_unicode(stats: dict) -> list[str]:
    uni, rep = stats["unicode"], stats["repeated_paragraphs"]
    overall, by_source = uni["overall"], uni["by_source"]
    lines = [
        "Counted in `title` and `body`; invisible characters are written as `\\uXXXX`. Nothing was removed.",
        "",
        "### Invisible characters (occurrences)",
        "",
    ]
    lines += _table(
        ["Character", "Code point", "Articles", "All sources", *_source_columns(uni)],
        [
            [
                f"{abbr}: {name}",
                f"U+{ord(ch):04X}",
                overall["invisible"][abbr]["articles"],
                overall["invisible"][abbr]["occurrences"],
                *(p["invisible"][abbr]["occurrences"] for p in by_source.values()),
            ]
            for ch, (abbr, name) in INVISIBLE_CHARS.items()
        ],
    )
    lines += ["### Whitespace, digits, Unicode form and paragraphs", ""]
    lines += _table(
        ["Check", "All sources", *_source_columns(uni)],
        [
            [label, overall["checks"][k], *(p["checks"][k] for p in by_source.values())]
            for k, label in UNICODE_CHECKS.items()
        ],
    )
    lines += [
        "### Language of the body",
        "",
        "*Khmer only* = Khmer characters and no Latin letters; *Latin only* = Latin letters and no Khmer (most likely",
        "an English article).",
        "",
    ]
    lines += _scope_table(
        uni,
        {
            "Khmer only": lambda p: p["body_scripts"]["khmer_only"],
            "Khmer + Latin": lambda p: p["body_scripts"]["khmer_and_latin"],
            "Latin only": lambda p: p["body_scripts"]["latin_only"],
            "Neither": lambda p: p["body_scripts"]["neither"],
        },
    )
    lines += [
        "### Repeated paragraphs (boilerplate candidates)",
        "",
        f"{rep['distinct']:,} distinct paragraphs appear in {rep['min_articles']} or more articles. "
        f"The {len(rep['top'])} most frequent:",
        "",
    ]
    lines += _table(
        ["Paragraph (first 60 characters)", "Articles", "Source"],
        [[_visible(t["text"], 60), t["articles"], ", ".join(t["sources"])] for t in rep["top"]],
        align="lrl",
    )
    return lines


def _findings(stats: dict) -> list[tuple[str, str]]:
    """(finding, recommended next step) pairs; every number comes from `stats`."""
    dup, uni, rep = stats["duplicates"], stats["unicode"], stats["repeated_paragraphs"]
    by_source = uni["by_source"]
    found: list[tuple[str, str]] = []

    def per_source(get: Callable[[dict], int], section: dict) -> str:
        return ", ".join(f"{s} {get(p):,}" for s, p in section.items() if get(p))

    authors = stats["missing"]
    if authors["overall"].get("author", {}).get("missing"):
        found.append(
            (
                f"{authors['overall']['author']['missing']:,} articles have no author "
                f"({per_source(lambda p: p['author']['missing'], authors['by_source'])}).",
                "Keep `null`; author is display metadata. Normalize it conservatively (no lowercasing, no merging).",
            )
        )
    keys_unique = dup["doc_id"]["groups"] == 0 and dup["url (raw)"]["groups"] == 0
    found.append(
        (
            ("`doc_id` and `url` are unique. " if keys_unique else "Duplicate `doc_id`/`url` values exist. ")
            + "Exact duplicates (excess records): "
            + ", ".join(f"{k} {dup[k]['excess_records']:,}" for k in ("title", "body", "title + body"))
            + ".",
            "Exact deduplication should start from identical bodies (or title + body); a shared title alone needs a "
            "manual check, because different articles can have the same headline.",
        )
    )
    short = stats["lengths"]["body"]
    short_label = _bin_label(*BODY_BINS[0])
    if short["overall"].get("bins", {}).get(short_label):
        found.append(
            (
                f"{short['overall']['bins'][short_label]:,} bodies are shorter than {BODY_BINS[0][1]} code points "
                f"({per_source(lambda p: p['bins'][short_label], short['by_source'])}).",
                "The cleaning step should inspect them (captions, teasers) rather than drop them blindly.",
            )
        )
    for s, hosts in stats["url_hosts"]["www_variants"].items():
        found.append(
            (
                f"`{s}` article URLs use both {' and '.join(f'`{h}`' for h in hosts)}.",
                "Agree as a team whether they are the same host before URL-based deduplication; `normalize_url` keeps "
                "`www.`.",
            )
        )
    zwsp = uni["overall"]["invisible"]["ZWSP"]
    if zwsp["occurrences"]:
        others = ", ".join(
            f"{a} {v['occurrences']:,}"
            for a, v in uni["overall"]["invisible"].items()
            if a != "ZWSP" and v["occurrences"]
        )
        config = stats.get("config", {})
        config_note = (
            f" The config's `zero_width.chars` has {config['empty']} empty entries of {config['total']}: replace "
            "them with real escapes (`\\u200b`, `\\u200c`, `\\u200d`, `\\u2060`, `\\ufeff`) first."
            if config.get("empty")
            else ""
        )
        found.append(
            (
                f"U+200B occurs {zwsp['occurrences']:,} times "
                f"({per_source(lambda p: p['invisible']['ZWSP']['occurrences'], by_source)}); other invisible "
                f"characters: {others or 'none'}.",
                "Normalization must remove or replace them identically for documents and queries. U+200B often marks "
                'Khmer word boundaries and its rate differs per source, so decide as a team whether it becomes "" or '
                '" ".' + config_note,
            )
        )
    checks = uni["overall"]["checks"]
    if checks["khmer_digit_articles"]:
        found.append(
            (
                f"{checks['khmer_digit_articles']:,} articles contain Khmer digits "
                f"({checks['khmer_digit_occurrences']:,} occurrences).",
                "Map ០-៩ to 0-9 with `crawler.core.utils.khmer_digits_to_ascii` so `២០២៦` matches `2026`.",
            )
        )
    blank = checks["empty_paragraphs"] + checks["empty_looking_paragraphs"]
    if blank or checks["repeated_space_articles"] or checks["title_edge_space_or_invisible"]:
        found.append(
            (
                f"{blank:,} empty or empty-looking paragraphs in {checks['articles_with_blank_paragraphs']:,} bodies; "
                f"{checks['repeated_space_articles']:,} articles with repeated spaces; "
                f"{checks['title_edge_space_or_invisible']:,} titles start/end with a space or invisible character. "
                f"Articles not already in NFC: {checks['not_nfc_articles']:,}.",
                "Collapse spaces without touching `\\n` (paragraph breaks), drop lines that become empty, trim titles, "
                "and still apply NFC as a safety step.",
            )
        )
    if rep["distinct"]:
        found.append(
            (
                f"{rep['distinct']:,} distinct paragraphs repeat in {rep['min_articles']} or more articles.",
                "Boilerplate candidates for the cleaning step (`clean_body()`); review the examples in section 7.",
            )
        )
    latin = uni["overall"]["body_scripts"]["latin_only"]
    if latin:
        found.append(
            (
                f"{latin:,} bodies have no Khmer characters, i.e. likely English "
                f"({per_source(lambda p: p['body_scripts']['latin_only'], by_source)}).",
                "Normalization must lowercase Latin letters; Khmer stop words do not apply to these articles.",
            )
        )
    return found


def _render_findings(stats: dict) -> list[str]:
    lines = []
    for i, (finding, step) in enumerate(_findings(stats), 1):
        lines += [f"{i}. **Finding:** {finding}  ", f"   **Next step:** {step}"]
    return [*lines, ""]


SECTIONS: tuple[tuple[str, Callable[[dict], list[str]]], ...] = (
    ("1. Executive Summary", _render_summary),
    ("2. Dataset Overview", _render_overview),
    ("3. Data Quality", _render_quality),
    ("4. Exact Duplicate Analysis", _render_duplicates),
    ("5. Text Length Analysis", _render_lengths),
    ("6. Publication Date Analysis", _render_dates),
    ("7. Unicode and Text Quality", _render_unicode),
    ("8. Key Findings and Recommendations", _render_findings),
)


def render_markdown_report(stats: dict) -> str:
    """Format the dict from analyze_raw_data (plus optional "files" and "config") as Markdown."""
    lines = ["# Raw Corpus EDA", "", "> Generated by `python -m preprocessing.eda`; re-run it instead of editing.", ""]
    for title, render in SECTIONS:
        lines += [f"## {title}", "", *render(stats)]
    return "\n".join(lines).rstrip("\n") + "\n"


def write_report(stats: dict, out_path: str | Path) -> Path:
    """Write the report as UTF-8 with LF line endings (identical bytes on every OS)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown_report(stats), encoding="utf-8", newline="\n")
    return out_path


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------


def _terminal_summary(stats: dict, out_path: Path) -> str:
    """ASCII-only summary (Windows consoles may not be able to print Khmer)."""
    ov, val, dup = stats["overview"], stats["validation"], stats["duplicates"]
    lines = [f"Raw EDA: {ov['total']:,} articles"]
    lines += [f"  {s:<16}{v['count']:>7,}  ({v['pct']:.1f}%)" for s, v in ov["by_source"].items()]
    lines.append(f"Schema: {val['valid']:,} valid, {val['invalid']:,} invalid")
    lines.append(
        "Exact duplicates (excess records): " + ", ".join(f"{k}={v['excess_records']}" for k, v in dup.items())
    )
    lines.append(f"Report written to {out_path}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exploratory data analysis of the raw crawl files.")
    parser.add_argument("--raw", nargs="+", type=Path, default=None, help="raw JSONL files (default: the 4 sites)")
    parser.add_argument("--out", type=Path, default=REPORT_PATH, help=f"Markdown report (default: {REPORT_PATH})")
    args = parser.parse_args(argv)

    paths = args.raw if args.raw is not None else default_raw_paths()
    file_stats: dict[str, dict] = {}
    try:
        stats = analyze_raw_data(iter_raw_records(paths, file_stats))
    except RawDataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    stats["files"] = describe_files(paths, file_stats)
    stats["config"] = zero_width_config_check()
    out_path = write_report(stats, args.out)
    print(_terminal_summary(stats, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
