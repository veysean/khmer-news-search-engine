import csv
import math

import pytest

import evaluation.evaluate as ev
from evaluation.evaluate import (
    EvaluationError,
    check_qrels,
    check_runs,
    load_test_queries,
    make_runs,
    mean_scores,
    query_scores,
    read_runs,
    score_runs,
    write_results,
    write_runs,
)

QUERY_HEADER = "qid\tquery\tset\tcategory\tintent\n"


class FakeEngine:
    """rank() returns fixed results per (query, method); records every call."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    def rank(self, query, method, tokenizer, k=10):
        self.calls.append((query, method, tokenizer, k))
        return self.results.get((query, method), [])[:k]


def _csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_run_ids_cover_every_method():
    assert ev.RUN_IDS == ["boolean_khmernltk", "tfidf_khmernltk", "bm25_khmernltk"]


def test_load_test_queries_drops_pilot_rows(tmp_path):
    (tmp_path / "sonika.tsv").write_text(
        QUERY_HEADER + "so-01\tq one\ttest\tc\ti\nso-11\tq pilot\tpilot\tc\ti\n", encoding="utf-8"
    )
    assert load_test_queries(tmp_path) == {"so-01": "q one"}


def test_make_runs_uses_engine_rank_with_k10():
    engine = FakeEngine({("q1", "bm25"): [("a", 2.0), ("b", 1.0)]})
    runs = make_runs(engine, {"x-01": "q1"}, ["bm25_tok", "tfidf_tok"])
    assert runs == {"bm25_tok": {"x-01": [("a", 2.0), ("b", 1.0)]}, "tfidf_tok": {"x-01": []}}
    assert engine.calls == [("q1", "bm25", "tok", 10), ("q1", "tfidf", "tok", 10)]


def test_write_runs_refuses_to_overwrite_without_force(tmp_path):
    runs = {"bm25_tok": {"x-01": [("a", 1.5)]}}
    write_runs(runs, tmp_path)
    with pytest.raises(FileExistsError):
        write_runs(runs, tmp_path)
    write_runs({"bm25_tok": {"x-01": [("b", 1.0)]}}, tmp_path, force=True)
    assert read_runs(["bm25_tok"], tmp_path) == {"bm25_tok": {"x-01": [("b", 1.0)]}}


def test_read_runs_reports_missing_file(tmp_path):
    with pytest.raises(EvaluationError, match="bm25_tok.tsv"):
        read_runs(["bm25_tok"], tmp_path)


def test_query_scores_hand_computed():
    grades = {"a": 2, "b": 0, "c": 1}
    s = query_scores(["b", "a", "c"], grades)
    assert s["p_at_10"] == pytest.approx(2 / 10)
    assert s["mrr_at_10"] == pytest.approx(1 / 2)
    dcg = 2 / math.log2(3) + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert s["ndcg_at_10"] == pytest.approx(dcg / idcg)


def test_score_runs_scores_every_qrels_query_even_without_results():
    qrels = {"x-01": {"a": 2}, "x-02": {"b": 1}}
    per_query = score_runs({"r": {"x-01": [("a", 1.0)]}}, qrels)
    assert per_query["r"]["x-01"] == {"ndcg_at_10": 1.0, "p_at_10": 0.1, "mrr_at_10": 1.0}
    assert per_query["r"]["x-02"] == {"ndcg_at_10": 0.0, "p_at_10": 0.0, "mrr_at_10": 0.0}
    assert mean_scores(per_query)["r"] == pytest.approx({"ndcg_at_10": 0.5, "p_at_10": 0.05, "mrr_at_10": 0.5})


def test_check_qrels_rejects_pilot_and_missing_queries():
    check_qrels({"x-01": {"a": 1}}, {"x-01"})
    with pytest.raises(EvaluationError, match="not test queries: x-11"):
        check_qrels({"x-01": {"a": 1}, "x-11": {"a": 1}}, {"x-01"})
    with pytest.raises(EvaluationError, match="no labels for test qid"):
        check_qrels({"x-01": {"a": 1}}, {"x-01", "x-02"})


def test_check_runs_rejects_unjudged_documents():
    qrels = {"x-01": {"a": 2, "b": 0}}
    check_runs({"r": {"x-01": [("a", 1.0), ("b", 0.5)]}}, qrels, {"x-01"})
    with pytest.raises(EvaluationError, match="x-01/c"):
        check_runs({"r": {"x-01": [("a", 1.0), ("c", 0.5)]}}, qrels, {"x-01"})
    with pytest.raises(EvaluationError, match="not test queries"):
        check_runs({"r": {"x-11": [("a", 1.0)]}}, qrels, {"x-01"})


def test_write_results_files_and_report(tmp_path):
    qrels = {"x-01": {"a": 2, "b": 1}, "x-02": {"c": 0}}
    runs = {
        "boolean_tok": {},
        "bm25_tok": {"x-01": [("a", 3.0), ("b", 2.0)], "x-02": [("c", 1.0)]},
    }
    paths = {
        "table_path": tmp_path / "results" / "results_table.csv",
        "per_query_path": tmp_path / "results" / "per_query.csv",
        "report_path": tmp_path / "docs" / "results.md",
    }
    means = write_results(score_runs(runs, qrels), qrels, runs, {"k1": 1.2, "b": 0.75}, **paths)

    assert means["bm25_tok"]["ndcg_at_10"] == pytest.approx(0.5)
    table = _csv(paths["table_path"])
    assert [r["run_id"] for r in table] == ["boolean_tok", "bm25_tok"]
    assert table[1] == {
        "run_id": "bm25_tok",
        "method": "bm25",
        "tokenizer": "tok",
        "queries": "2",
        "ndcg_at_10": "0.5000",
        "p_at_10": "0.1000",
        "mrr_at_10": "0.5000",
    }
    per_query = _csv(paths["per_query_path"])
    assert len(per_query) == 4
    assert per_query[0] == {
        "qid": "x-01",
        "run_id": "boolean_tok",
        "relevant": "2",
        "ndcg_at_10": "0.0000",
        "p_at_10": "0.0000",
        "mrr_at_10": "0.0000",
    }
    report = paths["report_path"].read_text(encoding="utf-8")
    assert "| bm25_tok | **0.5000** | **0.1000** | **0.5000** |" in report
    assert "boolean_tok returned no results for 2 queries" in report
    assert "for: x-02" in report

    with pytest.raises(FileExistsError):
        write_results(score_runs(runs, qrels), qrels, runs, {"k1": 1.2, "b": 0.75}, **paths)


def test_score_refuses_without_qrels(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "QRELS_PATH", tmp_path / "qrels.tsv")
    for name in ("RESULTS_TABLE_PATH", "PER_QUERY_PATH", "REPORT_PATH"):
        monkeypatch.setattr(ev, name, tmp_path / f"{name}.out")
    assert ev.main(["score"]) == 1
    assert "qrels.tsv not found" in capsys.readouterr().err
