"""Text normalization, applied identically to documents and queries.

normalize(text) runs these steps in order (switches in config/preprocessing_config.json):
  1. Unicode normalization (config["unicode_normalization"], "NFC"); combining marks are kept
  2. invisible characters (config["zero_width"]) via remove_zero_width()
  3. Khmer digits ០-៩ -> 0-9 (config["map_khmer_digits"]) via crawler.core.utils.khmer_digits_to_ascii
  4. Latin letters -> lowercase (config["lowercase_latin"]); Khmer has no case and is untouched
  5. whitespace: per line, NBSP/tabs/repeated spaces -> one space, lines stripped, empty lines dropped.
     Paragraphs stay separated by "\n" (the raw data's paragraph separator); "\r\n" and "\r" become "\n".
  6. Unicode normalization again, only if steps 2-5 left text that is not normalized
     (e.g. an invisible character removed between a letter and its accent), so normalize() is idempotent.

normalize() does NOT tokenize, remove punctuation or stop words, remove boilerplate or deduplicate.

normalize_author(author) is the conservative version for the `author` metadata field: steps 1, 2 and
whitespace only (one line), no lowercasing and no digit mapping, and returns None when nothing is left.

Which function for which raw field (used later by the corpus builder):
  title, body                  normalize()
  author                       normalize_author()
  url, outlinks                crawler.core.utils.normalize_url (already applied by the crawler)
  doc_id, source_site, published_date, category, crawled_at, crawled_by   unchanged

Use preprocessing.config.load_config() when `config` is None; the returned dict is cached and is never
modified here. Specified by tests/test_normalize.py.
"""

import re
import unicodedata

from crawler.core.utils import khmer_digits_to_ascii
from preprocessing.config import load_config

# Any whitespace except "\n": spaces, tabs, NBSP (U+00A0), other Unicode spaces. Not U+200B (not whitespace).
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
# Latin letters (Basic Latin, Latin-1 Supplement, Latin Extended-A/B, Latin Extended Additional).
_LATIN_RE = re.compile("[A-Z\u00c0-\u00de\u0100-\u024f\u1e00-\u1eff]")


def _get_config(config: dict | None) -> dict:
    return load_config() if config is None else config


def _unicode_form(text: str, config: dict) -> str:
    form = config.get("unicode_normalization")
    if not form or unicodedata.is_normalized(form, text):
        return text
    return unicodedata.normalize(form, text)


def zero_width_table(config: dict | None = None) -> dict[int, str]:
    """str.translate table built from config["zero_width"].

    Every character in "chars" is replaced with "replace_with", unless "replace_overrides" gives that character
    its own replacement (overrides may also add characters). Empty entries are ignored.
    """
    settings = _get_config(config).get("zero_width", {})
    default = settings.get("replace_with", "")
    overrides = settings.get("replace_overrides", {})
    table: dict[int, str] = {}
    for ch in [*settings.get("chars", []), *overrides]:
        if not ch:
            continue
        if len(ch) != 1:
            raise ValueError(f"zero_width entries must be single characters, got {ch!r}")
        table[ord(ch)] = overrides.get(ch, default)
    return table


def remove_zero_width(text: str, config: dict | None = None) -> str:
    """Replace every configured invisible character with its configured replacement (see zero_width_table).

    Only the configured characters change; Khmer letters, vowel signs, diacritics and ordinary spaces do not.
    """
    return text.translate(zero_width_table(config))


def lowercase_latin(text: str) -> str:
    """Lowercase Latin letters only (A-Z and accented Latin); Khmer and other scripts are unchanged."""
    return _LATIN_RE.sub(lambda m: m.group().lower(), text)


def normalize_whitespace(text: str) -> str:
    """Collapse horizontal whitespace inside each line, strip each line and drop empty lines.

    Line breaks are kept: paragraphs stay separated by a single "\\n". Never collapses "\\n" into a space.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    stripped = (_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in lines)
    return "\n".join(line for line in stripped if line)


def normalize(text: str, config: dict | None = None) -> str:
    """Apply steps 1-6 above (title, body and queries) and return the normalized text."""
    config = _get_config(config)
    text = _unicode_form(text, config)
    text = remove_zero_width(text, config)
    if config.get("map_khmer_digits", False):
        text = khmer_digits_to_ascii(text)
    if config.get("lowercase_latin", False):
        text = lowercase_latin(text)
    text = normalize_whitespace(text)
    return _unicode_form(text, config)


def normalize_author(author: str | None, config: dict | None = None) -> str | None:
    """Conservative normalization for author metadata.

    Unicode form + invisible characters + whitespace (all whitespace, newlines included, becomes one space).
    Unlike normalize(): no lowercasing, no digit mapping, so names, emails and staff codes keep their
    spelling. Placeholders (e.g. "សហការី") are kept. Returns None if the author is None or becomes empty.
    """
    if author is None:
        return None
    config = _get_config(config)
    text = remove_zero_width(_unicode_form(author, config), config)
    text = _unicode_form(" ".join(text.split()), config)
    return text or None
