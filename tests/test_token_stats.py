"""Tests for preprocessing/token_stats.py (small artificial token files)."""

from collections import Counter

import pytest

from common.jsonl import write_jsonl
from preprocessing.token_stats import PLOTS, corpus_stats, plot_all, removed_terms, render_markdown_report, stage_stats

TOKENS = [
    {"doc_id": "kt_1", "source_site": "kampucheathmey", "tokens": ["និង", "កម្ពុជា", "កម្ពុជា", "the"]},
    {"doc_id": "cen_2", "source_site": "cen", "tokens": ["និង", "ថៃ"]},
]
NOSTOP = [
    {"doc_id": "kt_1", "source_site": "kampucheathmey", "tokens": ["កម្ពុជា", "កម្ពុជា"]},
    {"doc_id": "cen_2", "source_site": "cen", "tokens": ["ថៃ"]},
]


@pytest.fixture
def stats(tmp_path):
    write_jsonl(tmp_path / "tokens.jsonl", TOKENS)
    write_jsonl(tmp_path / "nostop.jsonl", NOSTOP)
    return corpus_stats(tmp_path / "tokens.jsonl", tmp_path / "nostop.jsonl")


def test_stage_stats_counts():
    s = stage_stats(TOKENS)
    assert (s["docs"], s["total_tokens"], s["vocabulary"], s["hapax"]) == (2, 6, 4, 2)
    assert s["lengths_by_source"] == {"kampucheathmey": [4], "cen": [2]}
    assert s["top_terms"][:2] == [("និង", 2, 1.0), ("កម្ពុជា", 2, 0.5)]


def test_removed_terms_lists_only_terms_that_disappeared():
    assert removed_terms(Counter(a=5, b=3, c=1), Counter(b=3)) == [("a", 5), ("c", 1)]


def test_corpus_stats(stats):
    assert stats["tokens"]["total_tokens"] == 6
    assert stats["nostop"]["total_tokens"] == 3
    assert stats["removed_stopwords"] == [("និង", 2), ("the", 1)]


def test_report_has_every_section(stats, tmp_path):
    report = render_markdown_report(stats, [tmp_path / "figures" / "01.png"], tmp_path / "docs" / "report.md")
    for heading in ("## 1. Summary", "## 2.", "## 3.", "## 4.", "## 5.", "## 6. Figures"):
        assert heading in report
    assert "](../figures/01.png)" in report


def test_plot_all_writes_every_figure(stats, tmp_path):
    pytest.importorskip("matplotlib")
    figures = plot_all(stats, tmp_path)
    assert [f.name for f in figures] == list(PLOTS)
    assert all(f.stat().st_size > 0 for f in figures)
