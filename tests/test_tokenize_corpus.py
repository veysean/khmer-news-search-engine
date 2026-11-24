"""Tests for preprocessing/tokenize_corpus.py (small artificial corpus; khmer-nltk replaced by str.split)."""

import pytest

from common.jsonl import read_jsonl, write_jsonl
from preprocessing import tokenization
from preprocessing.tokenize_corpus import METADATA_FIELDS, tokenize_corpus, tokenize_records

RECORDS = [
    {
        "doc_id": "kt_1",
        "url": "https://www.kampucheathmey.com/a/1",
        "source_site": "kampucheathmey",
        "title": "កម្ពុជា និង ថៃ",
        "body_clean": "ការប្រកួត ។\nthe world cup",
        "author": None,
        "published_date": "2026-11-20",
    },
    {
        "doc_id": "cen_2",
        "url": "https://cen.com.kh/a/2",
        "source_site": "cen",
        "title": "ក្រុមហ៊ុន",
        "body_clean": "ហើយ",
        "author": "CEN",
        "published_date": None,
    },
]


@pytest.fixture(autouse=True)
def split_tokenizer(monkeypatch):
    monkeypatch.setattr(tokenization, "khmernltk_tokenize", str.split)


def test_tokenize_records_keeps_metadata_and_order():
    with_stop, without_stop, totals = tokenize_records(RECORDS)
    assert [r["doc_id"] for r in with_stop] == ["kt_1", "cen_2"]
    assert set(with_stop[0]) == {*METADATA_FIELDS, "tokens"}
    assert with_stop[0]["tokens"] == ["កម្ពុជា", "និង", "ថៃ", "ការប្រកួត", "the", "world", "cup"]
    assert without_stop[0]["tokens"] == ["កម្ពុជា", "ថៃ", "ការប្រកួត", "world", "cup"]
    assert without_stop[1]["tokens"] == ["ក្រុមហ៊ុន"]
    assert totals == {"tokens": 10, "no_punct": 9, "no_stopwords": 6}


def test_tokenize_corpus_writes_two_files_reproducibly(tmp_path):
    corpus, tokens, nostop = tmp_path / "corpus.jsonl", tmp_path / "tokens.jsonl", tmp_path / "nostop.jsonl"
    write_jsonl(corpus, RECORDS)
    tokenize_corpus(corpus, tokens, nostop)
    first = tokens.read_bytes(), nostop.read_bytes()
    tokenize_corpus(corpus, tokens, nostop)
    assert (tokens.read_bytes(), nostop.read_bytes()) == first
    assert [r["doc_id"] for r in read_jsonl(nostop)] == ["kt_1", "cen_2"]
