import json

import pytest

import retrieval.search as search
from common.paths import CONFIG_DIR
from indexing.inverted_index import InvertedIndex
from retrieval.search import SearchEngine


@pytest.fixture
def engine(tmp_path):
    InvertedIndex.build({"d1": ["a", "b"], "d2": ["a"]}).save(tmp_path / "khmernltk.json")
    return SearchEngine(corpus_path=tmp_path / "missing.jsonl", index_dir=tmp_path)


def test_bm25_uses_config_values(engine):
    config = json.loads((CONFIG_DIR / "preprocessing_config.json").read_text(encoding="utf-8"))["bm25"]
    retriever = engine._retriever("bm25", "khmernltk")
    assert (retriever.k1, retriever.b) == (config["k1"], config["b"])


def test_bm25_follows_config_change(engine, monkeypatch):
    monkeypatch.setattr(search, "load_config", lambda: {"bm25": {"k1": 2.0, "b": 0.5}})
    retriever = engine._retriever("bm25", "khmernltk")
    assert (retriever.k1, retriever.b) == (2.0, 0.5)


def test_boolean_order_newest_first(engine):
    engine.docs = {
        "a": {"published_date": "2024-01-01"},
        "b": {"published_date": "2026-05-01"},
        "c": {"published_date": None},
        "d": {"published_date": "2026-05-01"},
    }
    assert engine._newest_first({"a", "b", "c", "d"}) == ["b", "d", "a", "c"]
