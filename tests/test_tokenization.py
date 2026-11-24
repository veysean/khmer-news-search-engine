"""Tests for preprocessing/tokenization.py and the stop-word files."""

import copy

import pytest

from common.paths import ROOT
from preprocessing.config import load_config, load_stopwords
from preprocessing.normalize import normalize
from preprocessing.tokenization import (
    STEP_NAMES,
    analyze,
    analyze_steps,
    filter_tokens,
    get_tokenizer,
    is_punctuation,
    stopwords,
    strip_punctuation,
)

KM_FILE = ROOT / "preprocessing" / "stopwords_km.txt"
EN_FILE = ROOT / "preprocessing" / "stopwords_en.txt"


def config_with(**changes) -> dict:
    config = copy.deepcopy(load_config())
    config.update(changes)
    return config


def test_unknown_tokenizer_raises():
    with pytest.raises(ValueError):
        get_tokenizer("whitespace")


@pytest.mark.parametrize("token", ["។", "៕", ",", "...", "«»", "—", " "])
def test_is_punctuation(token):
    assert is_punctuation(token)


@pytest.mark.parametrize("token", ["ក", "2026", "a.", "ឆ្នាំ។"])
def test_is_not_punctuation(token):
    assert not is_punctuation(token)


def test_strip_punctuation_keeps_inner_punctuation():
    assert strip_punctuation("2026។") == "2026"
    assert strip_punctuation("(sangri-la),") == "sangri-la"
    assert strip_punctuation("3.5") == "3.5"
    assert strip_punctuation("។") == ""


def test_filter_tokens_returns_every_step():
    steps = filter_tokens(["និង", "កម្ពុជា", "។", "the", "cup,"])
    assert tuple(steps) == STEP_NAMES
    assert steps["no_punct"] == ["និង", "កម្ពុជា", "the", "cup"]
    assert steps["no_stopwords"] == ["កម្ពុជា", "cup"]


def test_filter_steps_can_be_switched_off():
    config = config_with(remove_punctuation=False, remove_stopwords=False)
    assert filter_tokens(["និង", "។"], config)["no_stopwords"] == ["និង", "។"]


def test_stop_words_match_whole_tokens_only():
    assert filter_tokens(["ការ", "ការងារ"])["no_stopwords"] == ["ការងារ"]


@pytest.mark.parametrize("path", [KM_FILE, EN_FILE])
def test_stop_word_files_are_normalized_and_unique(path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    words = [w for w in lines if w and not w.startswith("#")]
    assert words, path
    assert len(words) == len(set(words)), "duplicate stop words"
    assert all(normalize(w) == w for w in words), "stop words must already be normalized"


def test_stopwords_combines_khmer_and_english():
    stop = stopwords()
    assert load_stopwords(KM_FILE) | load_stopwords(EN_FILE) == stop
    assert {"និង", "បាន", "the", "of"} <= stop


def test_khmer_list_has_both_subscript_spellings():
    assert {"ប៉ុន្តែ", "ប៉ុន្ដែ"} <= load_stopwords(KM_FILE)


def test_khmer_list_keeps_content_words_and_negation():
    assert not {"ថ្មី", "ល្អ", "ស្វែងរក", "កម្ពុជា", "មិន"} & load_stopwords(KM_FILE)


@pytest.mark.slow
def test_analyze_issue_example():
    assert analyze("ការប្រកួតបាល់ទាត់") == ["ការប្រកួត", "បាល់ទាត់"]


@pytest.mark.slow
def test_analyze_normalizes_and_drops_punctuation_and_stop_words():
    assert analyze("ថ្ងៃ​ទី ២០ The World Cup, ឆ្នាំ២០២៦។ និង") == ["ថ្ងៃទី", "20", "world", "cup", "ឆ្នាំ", "2026"]


@pytest.mark.slow
def test_analyze_steps_keeps_raw_tokens():
    assert analyze_steps("កម្ពុជា។")["tokens"] == ["កម្ពុជា", "។"]


@pytest.mark.slow
def test_khmernltk_does_not_glue_words_across_lines():
    assert get_tokenizer("khmernltk")("world cup\nfifa") == ["world", "cup", "fifa"]


@pytest.mark.slow
def test_analyze_empty_text():
    assert analyze("") == []
    assert analyze(" ។ , ") == []
