import csv
import json

import pytest

import evaluation.pool as pool
import evaluation.tune_bm25 as tune
from common.jsonl import write_jsonl
from common.paths import JUDGMENTS_DIR, QRELS_PATH
from evaluation.files import read_qrels, write_qrels
from evaluation.pool import PoolError
from evaluation.tune_bm25 import (
    CONFIGS,
    DEFAULT,
    TuneError,
    build_pilot_pool,
    check_coverage,
    check_qrels_queries,
    cohen_kappa,
    exact_agreement,
    merge,
    rank_grid,
    score_grid,
    select_config,
)
from indexing.inverted_index import InvertedIndex
from retrieval.bm25 import BM25Retriever

MEMBERS = ("gechty", "sivmey", "sonika", "veysean")
HEADER = "qid\tquery\tset\tcategory\tintent\n"
PILOT = {"gechty": "alpha", "sivmey": "beta", "sonika": "alpha beta", "veysean": "gamma"}


def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _write(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# --- selection rule -------------------------------------------------------------------------------------------------


def _means(overrides):
    return {**dict.fromkeys(CONFIGS, 0.5), **overrides}


def test_select_unique_non_default_winner():
    s = select_config(_means({(2.0, 0.9): 0.7, (1.5, 0.5): 0.6}))
    assert (s.status, s.chosen, s.best) == ("unique", (2.0, 0.9), ((2.0, 0.9),))


def test_select_default_when_it_is_the_only_best():
    s = select_config(_means({DEFAULT: 0.9}))
    assert (s.status, s.chosen, s.best) == ("default", DEFAULT, (DEFAULT,))


def test_select_default_when_it_ties_for_best():
    s = select_config(_means({DEFAULT: 0.8, (0.9, 0.5): 0.8, (2.0, 0.9): 0.8}))
    assert (s.status, s.chosen) == ("default", DEFAULT)
    assert set(s.best) == {DEFAULT, (0.9, 0.5), (2.0, 0.9)}


def test_select_reports_no_winner_when_non_defaults_tie():
    s = select_config(_means({(0.9, 0.5): 0.8, (2.0, 0.9): 0.8}))
    assert (s.status, s.chosen, s.best) == ("tie", None, ((0.9, 0.5), (2.0, 0.9)))


def test_select_treats_floating_point_noise_as_a_tie():
    s = select_config(_means({DEFAULT: 0.8, (2.0, 0.9): 0.8 + 1e-15}))
    assert (s.status, s.chosen) == ("default", DEFAULT)


def test_select_all_equal_keeps_default():
    s = select_config(dict.fromkeys(CONFIGS, 0.0))
    assert (s.status, s.chosen, len(s.best)) == ("default", DEFAULT, len(CONFIGS))


# --- coverage and qrels validation -----------------------------------------------------------------------------------


def test_coverage_fails_on_any_unlabelled_retrieved_doc():
    rankings = {"q1": {(1.2, 0.75): ["a", "b"], (2.0, 0.9): ["a", "c"]}}
    with pytest.raises(TuneError, match="1 retrieved pair.*q1/c"):
        check_coverage(rankings, {"q1": {"a": 2, "b": 0}})


def test_coverage_never_treats_a_missing_query_as_zero():
    with pytest.raises(TuneError, match="no final relevance label"):
        check_coverage({"q1": {DEFAULT: ["a"]}}, {})


def test_coverage_passes_when_every_retrieved_doc_is_labelled():
    rankings = {"q1": {(1.2, 0.75): ["a", "b"], (2.0, 0.9): ["a", "c"]}}
    check_coverage(rankings, {"q1": {"a": 2, "b": 0, "c": 1, "unretrieved": 1}})


def test_qrels_must_cover_exactly_the_pilot_queries():
    with pytest.raises(TuneError, match="non-pilot qid.*ge-01"):
        check_qrels_queries({"ge-11": {"a": 1}, "ge-01": {"a": 1}}, {"ge-11"})
    with pytest.raises(TuneError, match="no labels for pilot qid.*ge-12"):
        check_qrels_queries({"ge-11": {"a": 1}}, {"ge-11", "ge-12"})


def test_score_grid_uses_ndcg_at_k_with_graded_labels():
    per_query = score_grid({"q": {(1.2, 0.75): ["b", "a"], (2.0, 0.9): ["a", "b"]}}, {"q": {"a": 2, "b": 0}})
    assert per_query["q"][(2.0, 0.9)] == pytest.approx(1.0)
    assert per_query["q"][(1.2, 0.75)] == pytest.approx(2 / 1.584962500721156 / 2)


def test_rank_grid_matches_bm25_retriever_per_config():
    index = InvertedIndex.build({"d1": ["x", "y"], "d2": ["x"] * 3 + ["z"] * 20, "d3": ["y"]})
    grid = rank_grid(index, {"q": ["x", "y"]}, k=3)
    assert set(grid["q"]) == set(CONFIGS)
    for (k1, b), ids in grid["q"].items():
        assert ids == [d for d, _ in BM25Retriever(index, k1, b).search(["x", "y"], 3)]


# --- agreement ------------------------------------------------------------------------------------------------------


def test_exact_agreement_and_kappa_known_values():
    pairs = [(1, 1), (1, 0), (0, 0), (0, 0)]
    assert exact_agreement(pairs) == 0.75
    # po = 0.75; rater A: 2x1, 2x0; rater B: 1x1, 3x0 -> pe = (2*1 + 2*3) / 16 = 0.5 -> kappa = 0.5
    assert cohen_kappa(pairs) == pytest.approx(0.5)


def test_kappa_undefined_cases_return_none():
    assert cohen_kappa([]) is None and exact_agreement([]) is None
    assert cohen_kappa([(2, 2), (2, 2)]) is None  # pe = 1: both raters always used the same single category


def test_kappa_defined_but_zero_or_negative():
    assert cohen_kappa([(0, 1), (1, 0)]) == pytest.approx(-1.0)
    assert cohen_kappa([(1, 1), (1, 0)]) == pytest.approx(0.0)


# --- pool -----------------------------------------------------------------------------------------------------------


def _queries():
    return [
        {"qid": f"{m[:2]}-11", "query": q, "intent": "intent", "set": "pilot", "author": m} for m, q in PILOT.items()
    ]


def _rankings():
    # Different configs return partly different documents; the pool must be their union.
    return {q["qid"]: {c: (["d1", "d2"] if c == DEFAULT else ["d2", "d3"]) for c in CONFIGS} for q in _queries()}


DOCS = {d: {"doc_id": d, "title": d, "url": f"https://x/{d}", "body_clean": d} for d in ("d1", "d2", "d3")}


def test_pilot_pool_covers_union_with_two_non_author_judges(tmp_path):
    out = tmp_path / "pilot"
    loads = build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1)
    counts = {}
    for sheet in (out / "to_judge").glob("*.tsv"):
        for row in _read(sheet):
            assert row["rel"] == "" and not row["qid"].startswith(sheet.stem[:2])
            counts[(row["qid"], row["doc_id"])] = counts.get((row["qid"], row["doc_id"]), 0) + 1
    assert len(counts) == 4 * 3 and set(counts.values()) == {2}
    assert sum(loads.values()) == 24
    runs = {r["run_id"] for r in _read(out / "pool_methods.tsv")}
    assert len(runs) == len(CONFIGS)
    manifest = json.loads((out / "pool_manifest.json").read_text(encoding="utf-8"))
    assert manifest["generator"] == "evaluation.tune_bm25" and manifest["pool"]["pairs"] == 12


def test_pilot_pool_refuses_test_queries(tmp_path):
    queries = _queries()
    queries[0] = {**queries[0], "set": "test"}
    with pytest.raises(TuneError, match="only pilot queries"):
        build_pilot_pool(DOCS, queries, _rankings(), tmp_path / "pilot")
    assert not (tmp_path / "pilot").exists()


def test_pilot_pool_never_writes_to_the_test_judgments_dir():
    with pytest.raises(TuneError, match="test judgments directory"):
        build_pilot_pool(DOCS, _queries(), _rankings(), JUDGMENTS_DIR)


def test_pilot_pool_refuses_overwrite_and_keeps_labelled_sheets(tmp_path):
    out = tmp_path / "pilot"
    build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1)
    with pytest.raises(FileExistsError):
        build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1)
    sheet = next((out / "to_judge").glob("*.tsv"))
    rows = _read(sheet)
    rows[0]["rel"] = "2"
    _write(sheet, rows, pool.SHEET_FIELDS)
    before = sheet.read_bytes()
    with pytest.raises(PoolError, match="already have a rel label"):
        build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1, force=True)
    assert sheet.read_bytes() == before


def test_pilot_pool_force_never_touches_human_files(tmp_path):
    out = tmp_path / "pilot"
    build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1)
    human = {out / "judge_sonika.tsv": "mine\n", out / "adjudication.tsv": "decided\n"}
    for path, text in human.items():
        path.write_text(text, encoding="utf-8")
    build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1, force=True)
    assert all(p.read_text(encoding="utf-8") == t for p, t in human.items())


# --- merge ----------------------------------------------------------------------------------------------------------


def _pooled(tmp_path):
    out = tmp_path / "pilot"
    build_pilot_pool(DOCS, _queries(), _rankings(), out, seed=1)
    return out


def _judge_all(out, label=lambda judge, qid, doc: int(doc[1:]) % 3):
    for sheet in sorted((out / "to_judge").glob("*.tsv")):
        rows = _read(sheet)
        for row in rows:
            row["rel"] = str(label(sheet.stem, row["qid"], row["doc_id"]))
        _write(out / f"judge_{sheet.stem}.tsv", rows, pool.SHEET_FIELDS)


def _disagree_on(target, judge_name="sonika", rel=0):
    def label(judge, qid, doc):
        return rel if (judge == judge_name and (qid, doc) == target) else int(doc[1:]) % 3

    return label


def _target(out):
    """A pair that sonika judges, so the disagreement helper always applies."""
    row = _read(out / "to_judge" / "sonika.tsv")[0]
    return row["qid"], row["doc_id"]


def test_merge_full_agreement_writes_qrels(tmp_path):
    out = _pooled(tmp_path)
    _judge_all(out)
    result = merge(out, tmp_path / "pilot_qrels.tsv")
    assert result.qrels_status == "written" and result.disagreements == 0 and not result.pending
    assert result.agreement["graded"]["agreement"] == 1.0
    qrels = read_qrels(tmp_path / "pilot_qrels.tsv")
    assert sum(len(v) for v in qrels.values()) == 12 and qrels["ge-11"]["d2"] == 2
    assert not (out / "adjudication.tsv").exists()


def test_merge_flags_disagreements_and_withholds_qrels(tmp_path):
    out = _pooled(tmp_path)
    target = _target(out)
    if int(target[1][1:]) % 3 == 0:  # make sure sonika's label really differs
        label = _disagree_on(target, rel=2)
    else:
        label = _disagree_on(target, rel=0)
    _judge_all(out, label)
    result = merge(out, tmp_path / "pilot_qrels.tsv")
    assert result.disagreements == 1 and result.pending == [target]
    assert result.qrels_status == "not written" and not (tmp_path / "pilot_qrels.tsv").exists()
    rows = _read(out / "adjudication.tsv")
    assert [(r["qid"], r["doc_id"], r["rel"]) for r in rows] == [(*target, "")]
    assert {rows[0]["judge_a"], rows[0]["judge_b"]} >= {"sonika"}


def _disagreement_setup(tmp_path):
    out = _pooled(tmp_path)
    target = _target(out)
    other = 2 if int(target[1][1:]) % 3 == 0 else 0
    _judge_all(out, _disagree_on(target, rel=other))
    merge(out, tmp_path / "pilot_qrels.tsv")
    return out, target


def _decide(out, rel):
    path = out / "adjudication.tsv"
    rows = _read(path)
    rows[0]["rel"] = rel
    _write(path, rows, tune.ADJUDICATION_FIELDS)


def test_adjudication_decision_is_used_and_preserved_on_rerun(tmp_path):
    out, target = _disagreement_setup(tmp_path)
    _decide(out, "1")
    result = merge(out, tmp_path / "pilot_qrels.tsv")
    assert result.qrels_status == "written" and not result.pending
    assert read_qrels(tmp_path / "pilot_qrels.tsv")[target[0]][target[1]] == 1
    before = (out / "adjudication.tsv").read_bytes()
    again = merge(out, tmp_path / "pilot_qrels.tsv")
    assert again.qrels_status == "unchanged"
    assert (out / "adjudication.tsv").read_bytes() == before
    assert _read(out / "adjudication.tsv")[0]["rel"] == "1"


def test_adjudication_decision_kept_when_new_disagreements_appear(tmp_path):
    out, target = _disagreement_setup(tmp_path)
    _decide(out, "1")
    # A second pair now disagrees too; the first decision must survive the rewrite.
    rows = _read(out / "judge_sonika.tsv")
    second = next(r for r in rows if (r["qid"], r["doc_id"]) != target)
    second["rel"] = "2" if second["rel"] != "2" else "0"
    _write(out / "judge_sonika.tsv", rows, pool.SHEET_FIELDS)
    result = merge(out, tmp_path / "pilot_qrels.tsv")
    assert result.pending == [(second["qid"], second["doc_id"])]
    decided = {(r["qid"], r["doc_id"]): r["rel"] for r in _read(out / "adjudication.tsv")}
    assert decided[target] == "1" and decided[(second["qid"], second["doc_id"])] == ""


def test_merge_refuses_when_judges_change_an_adjudicated_pair(tmp_path):
    out, target = _disagreement_setup(tmp_path)
    _decide(out, "1")
    _judge_all(out)  # the disagreement disappears after the decision was recorded
    before = (out / "adjudication.tsv").read_bytes()
    with pytest.raises(TuneError, match="adjudicated as 1, but the judges' labels changed"):
        merge(out, tmp_path / "pilot_qrels.tsv")
    assert (out / "adjudication.tsv").read_bytes() == before
    assert not (tmp_path / "pilot_qrels.tsv").exists()


def test_merge_never_overwrites_different_pilot_qrels(tmp_path):
    out = _pooled(tmp_path)
    _judge_all(out)
    qrels_path = tmp_path / "pilot_qrels.tsv"
    write_qrels(qrels_path, {"ge-11": {"d1": 2}})
    before = qrels_path.read_bytes()
    with pytest.raises(TuneError, match="refusing to overwrite"):
        merge(out, qrels_path)
    assert qrels_path.read_bytes() == before


def test_merge_never_modifies_completed_judge_sheets(tmp_path):
    out, _ = _disagreement_setup(tmp_path)
    sheets = {p: p.read_bytes() for p in out.glob("judge_*.tsv")}
    _decide(out, "2")
    merge(out, tmp_path / "pilot_qrels.tsv")
    assert all(p.read_bytes() == b for p, b in sheets.items())


def test_merge_refuses_the_test_qrels_path(tmp_path):
    out = _pooled(tmp_path)
    _judge_all(out)
    for target in (QRELS_PATH, tmp_path / "qrels.tsv"):
        with pytest.raises(TuneError, match="pilot_"):
            merge(out, target)


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda rows: rows[0].update(rel=""), "rel must be 0, 1 or 2"),
        (lambda rows: rows[0].update(rel="1.0"), "rel must be 0, 1 or 2"),
        (lambda rows: rows.pop(), "assigned pair\\(s\\) missing"),
        (lambda rows: rows.append({**rows[0]}), "labelled twice"),
        (lambda rows: rows[0].update(doc_id="zzz"), "not assigned to this judge"),
    ],
)
def test_merge_validates_completed_sheets(tmp_path, corrupt, message):
    out = _pooled(tmp_path)
    _judge_all(out)
    path = out / "judge_veysean.tsv"
    rows = _read(path)
    corrupt(rows)
    _write(path, rows, pool.SHEET_FIELDS)
    with pytest.raises(TuneError, match=message):
        merge(out, tmp_path / "pilot_qrels.tsv")
    assert not (tmp_path / "pilot_qrels.tsv").exists()


def test_merge_requires_every_judge_sheet(tmp_path):
    out = _pooled(tmp_path)
    _judge_all(out)
    (out / "judge_gechty.tsv").unlink()
    with pytest.raises(TuneError, match="judge_gechty.tsv"):
        merge(out, tmp_path / "pilot_qrels.tsv")


def test_merge_rejects_invalid_adjudication_label(tmp_path):
    out, _ = _disagreement_setup(tmp_path)
    _decide(out, "3")
    with pytest.raises(TuneError, match="rel must be 0, 1 or 2"):
        merge(out, tmp_path / "pilot_qrels.tsv")


# --- command line, end to end on temporary data ---------------------------------------------------------------------


@pytest.fixture
def env(tmp_path, monkeypatch):
    qdir = tmp_path / "queries"
    qdir.mkdir()
    for m, q in PILOT.items():
        (qdir / f"{m}.tsv").write_text(
            HEADER + f"{m[:2]}-01\tdelta\ttest\tc\tintent\n{m[:2]}-11\t{q}\tpilot\tc\tintent\n", encoding="utf-8"
        )
    docs = {}
    for i in range(30):
        docs[f"d{i:02d}"] = (
            ["alpha"] * (i % 4) + ["beta"] * (i % 3) + ["gamma"] * (i % 5 == 0) + ["delta"] + ["filler"] * (i % 7 * 5)
        )
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    InvertedIndex.build(docs, tokenizer="khmernltk").save(index_dir / "khmernltk.json")
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, [{"doc_id": d, "title": d, "url": f"https://x/{d}", "body_clean": d} for d in docs])

    judgments = tmp_path / "judgments"
    monkeypatch.setattr(tune, "QUERIES_DIR", qdir)
    monkeypatch.setattr(tune, "CORPUS_PATH", corpus)
    monkeypatch.setattr(tune, "INDEX_DIR", index_dir)
    monkeypatch.setattr(tune, "PILOT_DIR", judgments / "pilot")
    monkeypatch.setattr(tune, "PILOT_QRELS_PATH", judgments / "pilot_qrels.tsv")
    monkeypatch.setattr(tune, "RESULTS_PATH", tmp_path / "runs" / "bm25_tuning.tsv")
    monkeypatch.setattr(tune, "REPORT_PATH", tmp_path / "docs" / "bm25_tuning.md")
    monkeypatch.setattr(tune, "EXPECTED_PILOT_QUERIES", 4)
    monkeypatch.setattr(tune, "analyze", lambda text, tokenizer: text.split())
    monkeypatch.setattr(pool, "git_state", lambda exclude=None: {"commit": "abc", "dirty": False})
    return tmp_path


def _label(judge, qid, doc):
    return int(doc[1:]) % 3


def _run_to_qrels(env):
    assert tune.main(["pool"]) == 0
    _judge_all(env / "judgments" / "pilot", _label)
    assert tune.main(["merge"]) == 0


def test_end_to_end_pool_merge_score(env, capsys):
    _run_to_qrels(env)
    pilot = env / "judgments" / "pilot"
    assert {p.name for p in (pilot / "to_judge").iterdir()} == {f"{m}.tsv" for m in MEMBERS}
    manifest = json.loads((pilot / "pool_manifest.json").read_text(encoding="utf-8"))
    assert [q["qid"] for q in manifest["inputs"]["pilot_queries"]] == ["ge-11", "si-11", "so-11", "ve-11"]
    assert all("-01" not in r["qid"] for r in _read(pilot / "pool_methods.tsv"))  # no test query pooled

    assert tune.main(["score"]) == 0
    rows = _read(env / "runs" / "bm25_tuning.tsv")
    assert len(rows) == 4 * len(CONFIGS) + len(CONFIGS)
    assert {r["qid"] for r in rows} == {"ge-11", "si-11", "so-11", "ve-11", "all"}
    report = (env / "docs" / "bm25_tuning.md").read_text(encoding="utf-8")
    for heading in ("## Setup", "## Relevance judgments", "## Mean nDCG@10", "## Per-query nDCG@10", "## Selection"):
        assert heading in report
    assert "## Limitations" in report and "ge-01" not in report
    out = capsys.readouterr().out
    assert "selected:" in out or "no unique winner" in out


def test_score_mean_rows_are_macro_averages(env):
    _run_to_qrels(env)
    assert tune.main(["score"]) == 0
    rows = _read(env / "runs" / "bm25_tuning.tsv")
    for k1, b in CONFIGS:
        per = [float(r["ndcg_at_10"]) for r in rows if r["qid"] != "all" and (r["k1"], r["b"]) == (str(k1), str(b))]
        (mean,) = [float(r["ndcg_at_10"]) for r in rows if r["qid"] == "all" and (r["k1"], r["b"]) == (str(k1), str(b))]
        assert mean == pytest.approx(sum(per) / len(per), abs=1e-6)


def test_score_refuses_to_overwrite_without_force(env, capsys):
    _run_to_qrels(env)
    assert tune.main(["score"]) == 0
    assert tune.main(["score"]) == 1 and "rerun with --force" in capsys.readouterr().err
    assert tune.main(["score", "--force"]) == 0


def test_merge_exits_nonzero_while_adjudication_pending(env, capsys):
    assert tune.main(["pool"]) == 0
    pilot = env / "judgments" / "pilot"
    sheet = _read(pilot / "to_judge" / "sonika.tsv")[0]
    target = (sheet["qid"], sheet["doc_id"])
    other = 2 if int(target[1][1:]) % 3 == 0 else 0
    _judge_all(pilot, _disagree_on(target, rel=other))
    assert tune.main(["merge"]) == 1
    err = capsys.readouterr().err
    assert "still need a human" in err and target[1] in err
    assert not (env / "judgments" / "pilot_qrels.tsv").exists()
    assert tune.main(["score"]) == 1  # nothing to score yet


def test_score_refuses_when_inputs_changed_since_pool(env, capsys):
    _run_to_qrels(env)
    qfile = env / "queries" / "gechty.tsv"
    qfile.write_text(qfile.read_text(encoding="utf-8").replace("\talpha\t", "\tgamma\t"), encoding="utf-8")
    assert tune.main(["score"]) == 1
    assert "inputs changed since the pilot pool was built (pilot_queries)" in capsys.readouterr().err
    assert not (env / "runs" / "bm25_tuning.tsv").exists()


def test_score_refuses_qrels_that_disagree_with_judgments(env, capsys):
    _run_to_qrels(env)
    qrels_path = env / "judgments" / "pilot_qrels.tsv"
    qrels = read_qrels(qrels_path)
    qid = next(iter(qrels))
    qrels[qid].pop(next(iter(qrels[qid])))  # a missing label must never become 0
    write_qrels(qrels_path, qrels)
    assert tune.main(["score"]) == 1
    assert "does not match the judge sheets" in capsys.readouterr().err
    assert not (env / "runs" / "bm25_tuning.tsv").exists()


def test_pool_main_checks_number_of_pilot_queries(env, capsys, monkeypatch):
    monkeypatch.setattr(tune, "EXPECTED_PILOT_QUERIES", 12)
    assert tune.main(["pool"]) == 1
    assert "expected 12 pilot queries, found 4" in capsys.readouterr().err
    assert not (env / "judgments" / "pilot" / "pool_manifest.json").exists()
