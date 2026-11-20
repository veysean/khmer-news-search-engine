"""Helpers used by the crawler core and by site parsers."""

import re
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Tag

# Cambodia is UTC+7 all year (no DST), so a fixed offset is enough and works without tzdata.
CAMBODIA_TZ = timezone(timedelta(hours=7), "ICT")

KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

KHMER_MONTHS = {
    "មករា": 1,
    "កុម្ភៈ": 2,
    "កុម្ភះ": 2,
    "មីនា": 3,
    "មេសា": 4,
    "ឧសភា": 5,
    "មិថុនា": 6,
    "កក្កដា": 7,
    "សីហា": 8,
    "កញ្ញា": 9,
    "តុលា": 10,
    "វិច្ឆិកា": 11,
    "ធ្នូ": 12,
}
ENGLISH_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for m in names
}

_MONTH_ALT = "|".join(sorted(map(re.escape, {**KHMER_MONTHS, **ENGLISH_MONTHS}), key=len, reverse=True))
_ISO_RE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
_DMY_RE = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})")
_DAY_MONTH_YEAR_RE = re.compile(rf"(\d{{1,2}})\D{{0,20}}?({_MONTH_ALT})\D{{0,20}}?(\d{{4}})", re.IGNORECASE)
_MONTH_DAY_YEAR_RE = re.compile(rf"({_MONTH_ALT})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})", re.IGNORECASE)


def khmer_digits_to_ascii(text: str) -> str:
    """Map Khmer digits ០-៩ to ASCII 0-9."""
    return text.translate(KHMER_DIGITS)


def _month_number(name: str) -> int:
    return KHMER_MONTHS.get(name) or ENGLISH_MONTHS[name.lower()]


def _safe_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_date(text: str | None) -> str | None:
    """Parse a date written in Khmer or English into YYYY-MM-DD, or None.

    Handles e.g. "ថ្ងៃទី ១៥ ខែ មីនា ឆ្នាំ ២០២៥", "15/03/2025", "2025-03-15T10:00",
    "March 15, 2025", "15 March 2025". Day/month order for numeric dates is
    assumed to be D/M/Y unless the year comes first.
    """
    if not text:
        return None
    text = khmer_digits_to_ascii(text)
    if m := _ISO_RE.search(text):
        return _safe_date(int(m[1]), int(m[2]), int(m[3]))
    if m := _DMY_RE.search(text):
        return _safe_date(int(m[3]), int(m[2]), int(m[1]))
    if m := _DAY_MONTH_YEAR_RE.search(text):
        return _safe_date(int(m[3]), _month_number(m[2]), int(m[1]))
    if m := _MONTH_DAY_YEAR_RE.search(text):
        return _safe_date(int(m[3]), _month_number(m[1]), int(m[2]))
    return None


def now_iso() -> str:
    """Current time as ISO 8601 with the Cambodia offset, e.g. 2026-11-20T14:03:00+07:00."""
    return datetime.now(CAMBODIA_TZ).isoformat(timespec="seconds")


def normalize_url(url: str, base: str | None = None, keep_query: bool = False) -> str | None:
    """Canonical form used for `url`, `outlinks` and the web graph.

    Resolves relative links, lowercases scheme and host, re-encodes the path consistently
    (Khmer slugs may appear raw or percent-encoded), drops the fragment, drops the query
    unless `keep_query`, and strips a trailing slash. Returns None for non-http(s) links.
    """
    url = url.strip()
    if base:
        url = urljoin(base, url)
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    netloc = parts.hostname.lower()
    if parts.port and parts.port not in (80, 443):
        netloc += f":{parts.port}"
    path = quote(unquote(parts.path), safe="/-._~!$&'()*+,;=:@")
    path = path.rstrip("/") or "/"
    query = parts.query if keep_query else ""
    return urlunsplit((scheme, netloc, path, query, ""))


def make_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def text_or_none(element: Tag | None) -> str | None:
    """Stripped text of an element, or None if the element is missing/empty."""
    if element is None:
        return None
    text = element.get_text(" ", strip=True)
    return text or None


def join_paragraphs(paragraphs: Iterable[str | Tag]) -> str | None:
    """Join paragraph texts with \\n, dropping empty ones. Returns None if nothing is left."""
    texts = []
    for p in paragraphs:
        text = p.get_text(" ", strip=True) if isinstance(p, Tag) else p.strip()
        if text:
            texts.append(text)
    return "\n".join(texts) or None
