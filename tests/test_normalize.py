"""Tests for preprocessing/normalize.py (small artificial examples; never the raw corpus).

Invisible characters are written as escapes so the tests can be read.
"""

import copy
import json
import unicodedata

import pytest

from common.paths import CONFIG_DIR
from preprocessing.config import load_config
from preprocessing.normalize import (
    lowercase_latin,
    normalize,
    normalize_author,
    normalize_whitespace,
    remove_zero_width,
    zero_width_table,
)

ZWSP, ZWNJ, ZWJ, WJ, BOM, LRM, RLM, NBSP = (
    "\u200b",
    "\u200c",
    "\u200d",
    "\u2060",
    "\ufeff",
    "\u200e",
    "\u200f",
    "\u00a0",
)
INVISIBLE = [ZWSP, ZWNJ, ZWJ, WJ, BOM, LRM, RLM]

KHMER_SENTENCE = "ព្រះរាជាណាចក្រកម្ពុជា ជាតិ សាសនា ព្រះមហាក្សត្រ"
KHMER_MARKS = "ក្រុមហ៊ុន ស្រី ពុំ គំនិត ផ្ទះ ទៀត ឪពុក ញ៉ាំ សម្ដេច"  # coeng, vowel signs, diacritics


def config_with(**changes) -> dict:
    """A copy of the project config with top-level keys replaced (the cached config is never modified)."""
    config = copy.deepcopy(load_config())
    config.update(changes)
    return config


def zero_width_config(**changes) -> dict:
    zero_width = {**load_config()["zero_width"], **changes}
    return config_with(zero_width=zero_width)


def combining_marks(text: str) -> list[str]:
    return [c for c in text if unicodedata.category(c) in ("Mn", "Mc")]


# ---------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------


def test_config_file_is_valid_json_with_real_zero_width_characters():
    raw = json.loads((CONFIG_DIR / "preprocessing_config.json").read_text(encoding="utf-8"))
    chars = raw["zero_width"]["chars"]
    assert chars == INVISIBLE
    assert all(len(c) == 1 for c in chars)  # no empty strings
    assert raw["unicode_normalization"] == "NFC"
    assert raw["map_khmer_digits"] is True and raw["lowercase_latin"] is True


def test_custom_config_does_not_mutate_cached_project_config():
    before = copy.deepcopy(load_config())
    custom = zero_width_config(replace_overrides={ZWSP: " "})
    normalize(f"ក{ZWSP}ខ", custom)
    normalize_author(f"ក{ZWSP}ខ", custom)
    assert load_config() == before
    assert custom["zero_width"]["replace_overrides"] == {ZWSP: " "}


# ---------------------------------------------------------------------------------------------------------------
# Unicode normalization
# ---------------------------------------------------------------------------------------------------------------


def test_nfc_composes_decomposed_letters():
    assert normalize("Cafe\u0301", config_with(lowercase_latin=False)) == "Café"


def test_already_normalized_khmer_is_unchanged():
    assert normalize(KHMER_SENTENCE) == KHMER_SENTENCE


def test_khmer_vowels_coeng_and_diacritics_are_preserved():
    result = normalize(KHMER_MARKS)
    assert result == KHMER_MARKS
    assert combining_marks(result) == combining_marks(KHMER_MARKS)


def test_unusual_khmer_vowel_order_is_not_rewritten():
    misordered = "ទំាង"  # NIKAHIT before AA: reported by the EDA, deliberately not repaired
    assert normalize(misordered) == misordered


def test_mixed_khmer_and_english():
    assert normalize("លោក Hun Manet នាយករដ្ឋមន្ត្រី") == "លោក hun manet នាយករដ្ឋមន្ត្រី"


def test_unicode_normalization_can_be_disabled():
    assert normalize("e\u0301", config_with(unicode_normalization=None)) == "e\u0301"


# ---------------------------------------------------------------------------------------------------------------
# Zero-width and other invisible characters
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("char", INVISIBLE, ids=lambda c: f"U+{ord(c):04X}")
def test_each_configured_invisible_character_is_removed(char):
    assert remove_zero_width(f"កម្ពុជា{char}ថ្មី") == "កម្ពុជាថ្មី"
    assert normalize(f"កម្ពុជា{char}ថ្មី") == "កម្ពុជាថ្មី"


def test_zwsp_removal_rejoins_split_words_and_numbers():
    assert normalize(f"ប្រទេស{ZWSP}អេ{ZWSP}ស្ប៉ា{ZWSP}ញ") == "ប្រទេសអេស្ប៉ាញ"  # Spain written as 3 syllables
    assert normalize(f"ថ្ងៃទី២{ZWSP}៤") == "ថ្ងៃទី24"


def test_ordinary_spaces_and_nbsp_are_not_zero_width():
    assert remove_zero_width("ក ខ") == "ក ខ"
    assert remove_zero_width(f"ក{NBSP}ខ") == f"ក{NBSP}ខ"  # NBSP is handled by the whitespace step


def test_replace_override_turns_zwsp_into_a_space():
    config = zero_width_config(replace_overrides={ZWSP: " "})
    assert remove_zero_width(f"ក{ZWSP}ខ{LRM}គ", config) == "ក ខគ"
    assert normalize(f"ក{ZWSP} ខ", config) == "ក ខ"  # the extra space is collapsed


def test_empty_config_entries_are_ignored():
    config = zero_width_config(chars=["", ZWSP, ""])
    assert zero_width_table(config) == {ord(ZWSP): ""}
    assert remove_zero_width(f"ក{ZWSP}ខ{LRM}", config) == f"កខ{LRM}"  # only the configured character


def test_multi_character_entry_is_rejected():
    with pytest.raises(ValueError, match="single characters"):
        remove_zero_width("ក", zero_width_config(chars=["ab"]))


def test_custom_config_without_zero_width_section_changes_nothing():
    config = config_with()
    del config["zero_width"]
    assert remove_zero_width(f"ក{ZWSP}ខ", config) == f"ក{ZWSP}ខ"


# ---------------------------------------------------------------------------------------------------------------
# Khmer digits
# ---------------------------------------------------------------------------------------------------------------


def test_all_khmer_digits_are_mapped():
    assert normalize("០១២៣៤៥៦៧៨៩") == "0123456789"


def test_khmer_date_example():
    assert normalize("ថ្ងៃទី ២០ ខែ វិច្ឆិកា ឆ្នាំ ២០២៦") == "ថ្ងៃទី 20 ខែ វិច្ឆិកា ឆ្នាំ 2026"


def test_digit_mapping_respects_config_and_keeps_ascii_digits():
    assert normalize("ឆ្នាំ ២០២៦", config_with(map_khmer_digits=False)) == "ឆ្នាំ ២០២៦"
    assert normalize("ឆ្នាំ 2026 និង ៣") == "ឆ្នាំ 2026 និង 3"


# ---------------------------------------------------------------------------------------------------------------
# Latin lowercase
# ---------------------------------------------------------------------------------------------------------------


def test_latin_lowercase():
    assert normalize("CAMBODIA News Technology") == "cambodia news technology"
    assert normalize("ÉCOLE Ångström") == "école ångström"


def test_lowercase_leaves_khmer_and_other_scripts_unchanged():
    assert lowercase_latin(KHMER_MARKS) == KHMER_MARKS
    assert lowercase_latin("ΑΒΓ ASEAN") == "ΑΒΓ asean"  # only Latin letters are lowercased


def test_lowercase_can_be_disabled():
    assert normalize("CAMBODIA កម្ពុជា", config_with(lowercase_latin=False)) == "CAMBODIA កម្ពុជា"


# ---------------------------------------------------------------------------------------------------------------
# Whitespace and paragraphs
# ---------------------------------------------------------------------------------------------------------------


def test_spaces_tabs_and_nbsp_collapse_within_a_line():
    assert normalize(f"ក  ខ\tគ{NBSP}{NBSP}ឃ   ង") == "ក ខ គ ឃ ង"


def test_lines_are_stripped():
    assert normalize(f"  {NBSP}ភ្នំពេញ៖ ព័ត៌មាន \t") == "ភ្នំពេញ៖ ព័ត៌មាន"


def test_paragraph_breaks_are_preserved():
    body = "កថាខណ្ឌទីមួយ។\nកថាខណ្ឌទីពីរ។\nកថាខណ្ឌទីបី។"
    assert normalize(body) == body
    assert normalize(body).count("\n") == 2  # never flattened into one line


def test_line_endings_and_empty_lines():
    assert normalize("ក\r\nខ\rគ") == "ក\nខ\nគ"
    assert normalize("ក\n\n\nខ") == "ក\nខ"  # empty paragraphs are dropped, the break stays


def test_empty_looking_lines_are_dropped():
    body = f"ក\n{ZWSP}\n {NBSP}\t\nខ\n{ZWSP}{ZWSP} "
    assert normalize(body) == "ក\nខ"


def test_normalize_whitespace_alone_keeps_zero_width_characters():
    assert normalize_whitespace(f" ក{ZWSP} \n\n ខ ") == f"ក{ZWSP}\nខ"


def test_punctuation_is_kept():
    text = "ភ្នំពេញ៖ «ព័ត៌មាន» (ថ្មី)! ១,៣០០ ដុល្លារ។"
    assert normalize(text) == "ភ្នំពេញ៖ «ព័ត៌មាន» (ថ្មី)! 1,300 ដុល្លារ។"


# ---------------------------------------------------------------------------------------------------------------
# Author
# ---------------------------------------------------------------------------------------------------------------


def test_author_none_stays_none():
    assert normalize_author(None) is None


def test_author_whitespace_is_normalized_and_case_kept():
    assert normalize_author("  Hun   Manet  ") == "Hun Manet"
    assert normalize_author(f"Chan{NBSP}Sotheavy\n") == "Chan Sotheavy"
    assert normalize_author("chean virakbot") == "chean virakbot"  # not capitalized either


def test_khmer_author_names_are_intact():
    assert normalize_author("អ៊ាង ប៊ុនរិទ្ធ") == "អ៊ាង ប៊ុនរិទ្ធ"
    assert normalize_author(f"វិរៈ{ZWSP}បុត្រ") == "វិរៈបុត្រ"
    assert normalize_author("សហការី") == "សហការី"  # placeholder kept, not treated as missing


def test_author_emails_codes_and_digits_are_not_changed():
    assert normalize_author("ad@dap-news.com") == "ad@dap-news.com"
    assert normalize_author("PH104") == "PH104"
    assert normalize_author("អ្នកយកព័ត៌មាន ១") == "អ្នកយកព័ត៌មាន ១"  # no digit mapping for names


@pytest.mark.parametrize("author", ["", "   ", f"{ZWSP}{NBSP} ", f"{BOM}\n"])
def test_author_that_becomes_empty_is_none(author):
    assert normalize_author(author) is None


# ---------------------------------------------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------------------------------------------


def test_empty_string():
    assert normalize("") == ""
    assert normalize(f" {ZWSP}\n\n{NBSP} ") == ""


IDEMPOTENCE_CASES = [
    KHMER_SENTENCE,
    KHMER_MARKS,
    f"  លោក  Hun{NBSP}Sen\t២០២៦ \n\n{ZWSP}\nអេ{ZWSP}ស្ប៉ា{ZWSP}ញ ",
    "CAMBODIA News\r\nTechnology",
    f"e{ZWSP}\u0301",  # removing ZWSP brings the accent next to its letter
    "",
]


@pytest.mark.parametrize("text", IDEMPOTENCE_CASES)
def test_normalize_is_idempotent(text):
    once = normalize(text)
    assert normalize(once) == once


def test_idempotence_after_zero_width_removal_creates_a_composable_pair():
    assert normalize(f"e{ZWSP}\u0301") == "é"


@pytest.mark.parametrize("author", ["  Hun   Manet ", f"វិរៈ{ZWSP}បុត្រ", "e\u0301", None])
def test_normalize_author_is_idempotent(author):
    once = normalize_author(author)
    assert normalize_author(once) == once


def test_documents_and_queries_normalize_the_same_way():
    assert normalize("CAMBODIA ២០២៦") == normalize("cambodia 2026") == "cambodia 2026"
