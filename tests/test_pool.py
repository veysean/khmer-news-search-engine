import csv
import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter

import pytest

import evaluation.pool as pool
from evaluation.pool import (
    PoolError,
    assign_judges,
    build_pool,
    check_outputs,
    pool_query,
    read_query_rows,
    read_test_queries,
    snippet,
)
from indexing.inverted_index import InvertedIndex
from preprocessing.config import load_config

HEADER = "qid\tquery\tset\tcategory\tintent\n"
MEMBERS = ("sonika", "veysean", "sivmey", "gechty")


def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_pool_query_keeps_each_doc_once():
    ids, rows = pool_query({"bm25_t": ["a", "c"], "tfidf_t": ["c", "b"]}, seed=1, qid="q1")
    assert sorted(ids) == ["a", "b", "c"]
    assert [(r["run_id"], r["rank"], r["doc_id"]) for r in rows] == [
        ("bm25_t", 1, "a"),
        ("bm25_t", 2, "c"),
        ("tfidf_t", 1, "c"),
        ("tfidf_t", 2, "b"),
    ]


def test_pool_query_shuffle_is_reproducible():
    first, _ = pool_query({"r": list("abcdefgh")}, seed=5, qid="q1")
    again, _ = pool_query({"r": list("abcdefgh")}, seed=5, qid="q1")
    assert first == again


def test_assign_judges_skips_author_and_balances():
    judges = ["a", "b", "c", "d"]
    sizes = {f"{j}-{i}": 20 for j in judges for i in range(10)}
    authors = {qid: qid.split("-")[0] for qid in sizes}
    assignment = assign_judges(sizes, authors, judges, seed=1)
    load = Counter()
    for qid, chosen in assignment.items():
        assert len(chosen) == 2 and authors[qid] not in chosen
        load.update({j: sizes[qid] for j in chosen})
    assert max(load.values()) - min(load.values()) <= 20


def test_snippet_is_one_line_and_truncated():
    s = snippet({"body_clean": "x\ty\n" * 200}, n=10)
    assert "\n" not in s and "\t" not in s and s.endswith("…")


class FakeEngine:
    docs = {d: {"doc_id": d, "url": f"https://x/{d}", "title": d, "body_clean": d} for d in "abcdef"}

    def rank(self, query, method, tokenizer, k=10):
        ids = {"boolean": "ab", "tfidf": "bcd", "bm25": "def"}[method]
        return [(d, 1.0) for d in ids[:k]]


def test_build_pool_every_pair_in_two_sheets(tmp_path, monkeypatch):
    queries_dir = tmp_path / "queries"
    queries_dir.mkdir()
    for member in ("sonika", "veysean", "sivmey", "gechty"):
        (queries_dir / f"{member}.tsv").write_text(
            "qid\tquery\tset\tcategory\tintent\n"
            f"{member}-01\tq\ttest\tnational\tintent\n"
            f"{member}-p1\tq\tpilot\tnational\tintent\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(pool, "RUN_IDS", ["boolean_t", "tfidf_t", "bm25_t"])
    queries = read_test_queries(queries_dir)
    assert len(queries) == 4

    build_pool(FakeEngine(), queries, k=10, seed=1, out_dir=tmp_path)
    counts = Counter()
    for sheet in (tmp_path / "to_judge").glob("*.tsv"):
        for row in _read(sheet):
            assert row["rel"] == "" and not row["qid"].startswith(sheet.stem)
            counts[(row["qid"], row["doc_id"])] += 1
    assert len(counts) == 4 * 6 and set(counts.values()) == {2}
    assert {r["run_id"] for r in _read(tmp_path / "pool_methods.tsv")} == {"boolean_t", "tfidf_t", "bm25_t"}


# --- query validation ---------------------------------------------------------------------------------------------


def _queries(tmp_path, files):
    d = tmp_path / "queries"
    d.mkdir()
    for member, text in files.items():
        (d / f"{member}.tsv").write_text(text, encoding="utf-8")
    return d


def _valid_files(extra=None):
    files = {m: HEADER + f"{m}-01\tq\ttest\tnational\tintent\n{m}-p1\tq\tpilot\tnational\tintent\n" for m in MEMBERS}
    files.update(extra or {})
    return files


def test_read_queries_rejects_duplicate_qid_in_one_file(tmp_path):
    d = _queries(tmp_path, _valid_files({"sonika": HEADER + "x-01\tq\ttest\tc\ti\nx-01\tq2\ttest\tc\ti\n"}))
    with pytest.raises(PoolError, match="duplicate qid x-01"):
        read_test_queries(d)


def test_read_queries_rejects_duplicate_qid_across_files_and_sets(tmp_path):
    d = _queries(tmp_path, _valid_files({"veysean": HEADER + "sonika-p1\tq\ttest\tc\ti\n"}))
    with pytest.raises(PoolError, match="duplicate qid sonika-p1"):
        read_test_queries(d)


def test_read_queries_rejects_missing_column(tmp_path):
    d = _queries(tmp_path, {"sonika": "qid\tquery\tset\tcategory\nso-01\tq\ttest\tc\n"})
    with pytest.raises(PoolError, match="missing required column.*intent"):
        read_test_queries(d)


def test_read_queries_rejects_empty_file_and_empty_dir(tmp_path):
    with pytest.raises(PoolError, match="no query files"):
        read_test_queries(tmp_path)
    d = _queries(tmp_path, {"sonika": ""})
    with pytest.raises(PoolError, match="empty file"):
        read_test_queries(d)


@pytest.mark.parametrize("query_set", ["test", "pilot"])
@pytest.mark.parametrize(("query", "intent", "field"), [("  ", "i", "query"), ("q", "", "intent")])
def test_read_queries_rejects_empty_query_or_intent(tmp_path, query_set, query, intent, field):
    d = _queries(tmp_path, {"sonika": HEADER + f"so-01\t{query}\t{query_set}\tc\t{intent}\n"})
    with pytest.raises(PoolError, match=f"so-01: empty {field}"):
        read_test_queries(d)


@pytest.mark.parametrize("bad_set", ["dev", "", "tests"])
def test_read_queries_rejects_invalid_set(tmp_path, bad_set):
    d = _queries(tmp_path, {"sonika": HEADER + f"so-01\tq\t{bad_set}\tc\ti\n"})
    with pytest.raises(PoolError, match="set must be one of"):
        read_test_queries(d)


def test_read_queries_normalizes_set_and_keeps_pilot_out(tmp_path):
    d = _queries(tmp_path, {"sonika": HEADER + "so-01\tq\t Test \tc\ti\nso-11\tq\tPILOT\tc\ti\n"})
    assert [r["set"] for r in read_query_rows(d)] == ["test", "pilot"]
    assert [(r["qid"], r["set"], r["author"]) for r in read_test_queries(d)] == [("so-01", "test", "sonika")]


@pytest.mark.parametrize("line", ["so-01\tq\ttest\tc\n", "so-01\tq\ttest\tc\ti\textra\n", " \tq\ttest\tc\ti\n"])
def test_read_queries_rejects_malformed_rows(tmp_path, line):
    d = _queries(tmp_path, {"sonika": HEADER + line})
    with pytest.raises(PoolError, match="sonika.tsv:2"):
        read_test_queries(d)


def test_build_pool_refuses_pilot_queries(tmp_path):
    queries = [{"qid": "so-11", "query": "q", "intent": "i", "set": "pilot", "author": "sonika"}]
    with pytest.raises(PoolError, match="test queries only"):
        build_pool(FakeEngine(), queries, out_dir=tmp_path)


# --- corpus and output safety -------------------------------------------------------------------------------------


def _test_queries(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "RUN_IDS", ["boolean_t", "tfidf_t", "bm25_t"])
    return read_test_queries(_queries(tmp_path, _valid_files()))


def _snapshot(directory):
    return {p: p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def _edit_sheet(sheet):
    """Change a cell of a blank sheet but keep every rel blank (a stale, unlabeled sheet)."""
    text = sheet.read_text(encoding="utf-8")
    sheet.write_text(text.replace("\tq\t", "\tq-edited\t", 1), encoding="utf-8")


def _label_sheet(sheet, value="2"):
    """Fill rel on the first data row, as a judge typing into the blank sheet would."""
    header, first, *rest = sheet.read_text(encoding="utf-8").split("\n")
    assert first.endswith("\t")
    sheet.write_text("\n".join([header, first + value, *rest]), encoding="utf-8")


def test_build_pool_rejects_documents_missing_from_corpus(tmp_path, monkeypatch):
    queries = _test_queries(tmp_path, monkeypatch)

    class MissingDocEngine(FakeEngine):
        docs = {d: v for d, v in FakeEngine.docs.items() if d != "c"}

    out = tmp_path / "out"
    with pytest.raises(PoolError, match=r"4 pooled document\(s\) missing from the corpus: .*/c"):
        build_pool(MissingDocEngine(), queries, out_dir=out)
    assert not out.exists()


def test_build_pool_refuses_to_overwrite_without_force(tmp_path, monkeypatch):
    queries = _test_queries(tmp_path, monkeypatch)
    out = tmp_path / "out"
    build_pool(FakeEngine(), queries, seed=1, out_dir=out)
    _edit_sheet(out / "to_judge" / "sonika.tsv")
    before = _snapshot(out)

    with pytest.raises(FileExistsError, match="--force"):
        build_pool(FakeEngine(), queries, seed=1, out_dir=out)
    assert _snapshot(out) == before


@pytest.mark.parametrize("label", ["0", "1", "2", " 2 ", "x"])
def test_force_never_overwrites_a_sheet_with_labels(tmp_path, monkeypatch, label):
    queries = _test_queries(tmp_path, monkeypatch)
    out = tmp_path / "out"
    build_pool(FakeEngine(), queries, seed=1, out_dir=out)
    _label_sheet(out / "to_judge" / "veysean.tsv", label)
    before = _snapshot(out)

    for force in (False, True):
        with pytest.raises(PoolError, match=r"veysean\.tsv: 1 row\(s\) already have a rel label.*judge_veysean\.tsv"):
            build_pool(FakeEngine(), queries, seed=1, out_dir=out, force=force)
    assert _snapshot(out) == before


def test_force_never_overwrites_an_unreadable_sheet(tmp_path, monkeypatch):
    queries = _test_queries(tmp_path, monkeypatch)
    out = tmp_path / "out"
    build_pool(FakeEngine(), queries, seed=1, out_dir=out)
    (out / "to_judge" / "sonika.tsv").write_text("not a sheet\n", encoding="utf-8")
    before = _snapshot(out)
    with pytest.raises(PoolError, match="not a readable judging sheet"):
        build_pool(FakeEngine(), queries, seed=1, out_dir=out, force=True)
    assert _snapshot(out) == before


def test_build_pool_force_overwrites_only_generated_files(tmp_path, monkeypatch):
    queries = _test_queries(tmp_path, monkeypatch)
    out = tmp_path / "out"
    build_pool(FakeEngine(), queries, seed=1, out_dir=out)
    generated = _snapshot(out)
    assert {p.relative_to(out).as_posix() for p in generated} == {
        *(f"to_judge/{m}.tsv" for m in MEMBERS),
        "pool_methods.tsv",
        "pool_manifest.json",
    }

    human = {name: f"{name} stays\n" for name in ("judge_sonika.tsv", "qrels.tsv", "pilot_qrels.tsv")}
    for name, text in human.items():
        (out / name).write_text(text, encoding="utf-8")
    _edit_sheet(out / "to_judge" / "sonika.tsv")

    build_pool(FakeEngine(), queries, seed=1, out_dir=out, force=True)
    after = _snapshot(out)
    assert {p: b for p, b in after.items() if p in generated} == generated  # regenerated, byte-identical
    assert {name: (out / name).read_text(encoding="utf-8") for name in human} == human


@pytest.mark.parametrize("name", ["qrels.tsv", "judge_sonika.tsv", "pilot_qrels.tsv", "to_judge/judge_x.tsv", "x.tsv"])
def test_check_outputs_never_targets_human_judgments(tmp_path, name):
    with pytest.raises(PoolError, match="refusing to write"):
        check_outputs([tmp_path / name], tmp_path, force=True)


def test_manifest_records_params_and_metadata(tmp_path, monkeypatch):
    queries = _test_queries(tmp_path, monkeypatch)
    out = tmp_path / "out"
    loads = build_pool(FakeEngine(), queries, seed=1, out_dir=out, metadata={"bm25": {"k1": 1.2, "b": 0.75}})
    manifest = json.loads((out / "pool_manifest.json").read_text(encoding="utf-8"))
    assert manifest["bm25"] == {"k1": 1.2, "b": 0.75}
    assert manifest["params"] == {
        "k": 10,
        "seed": 1,
        "judges_per_query": 2,
        "snippet_chars": pool.SNIPPET_CHARS,
        "run_ids": ["boolean_t", "tfidf_t", "bm25_t"],
    }
    assert manifest["pool"]["pairs"] == 4 * 6 and manifest["pool"]["pairs_per_judge"] == loads
    assert sum(manifest["pool"]["queries_per_judge"].values()) == 4 * 2


def test_git_state_without_git(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(pool.subprocess, "run", no_git)
    assert pool.git_state(tmp_path, ["out"]) == {
        "commit": None,
        "dirty": None,
        "diff_sha256": None,
        "untracked": None,
        "excluded": ["out"],
    }


def test_generated_pathspecs_are_repo_relative(tmp_path):
    assert pool.generated_pathspecs(tmp_path / "data" / "judgments", tmp_path) == [
        "data/judgments/to_judge",
        "data/judgments/pool_methods.tsv",
        "data/judgments/pool_manifest.json",
    ]
    assert pool.generated_pathspecs() == [
        "data/judgments/to_judge",
        "data/judgments/pool_methods.tsv",
        "data/judgments/pool_manifest.json",
    ]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_state_clean_dirty_and_excluded_outputs(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True).stdout.decode().strip()

    git("init", "-q")
    for key, value in [("user.name", "t"), ("user.email", "t@example.invalid"), ("core.autocrlf", "false")]:
        git("config", key, value)
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "pool_methods.tsv").write_text("qid\n", encoding="utf-8")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "init")
    head = git("rev-parse", "HEAD")
    exclude = ["out/to_judge", "out/pool_methods.tsv", "out/pool_manifest.json"]

    clean = pool.git_state(tmp_path, exclude)
    assert clean == {"commit": head, "dirty": False, "diff_sha256": None, "untracked": [], "excluded": exclude}

    # Writing the pool's own outputs (new or changed) leaves the recorded state clean: no self-reference.
    (tmp_path / "out" / "to_judge").mkdir()
    (tmp_path / "out" / "to_judge" / "a.tsv").write_text("qid\trel\n", encoding="utf-8")
    (tmp_path / "out" / "pool_manifest.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "out" / "pool_methods.tsv").write_text("qid\nchanged\n", encoding="utf-8")
    assert pool.git_state(tmp_path, exclude) == clean

    # A change to the source makes it dirty, with a stable diff hash.
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    dirty = pool.git_state(tmp_path, exclude)
    assert dirty["commit"] == head and dirty["dirty"] is True and dirty["untracked"] == []
    assert dirty["diff_sha256"] and pool.git_state(tmp_path, exclude) == dirty

    # An untracked source file is listed by name and also counts as dirty.
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("n\n", encoding="utf-8")
    untracked = pool.git_state(tmp_path, exclude)
    assert untracked["dirty"] is True and untracked["diff_sha256"] is None and untracked["untracked"] == ["notes.txt"]


class MetaEngine(FakeEngine):
    def __init__(self, index_dir):
        self.index_dir = index_dir
        self.docs = {"a": {}, "b": {}}

    def index(self, tokenizer):
        return InvertedIndex.load(self.index_dir / f"{tokenizer}.json")


def test_pool_metadata_describes_inputs_reproducibly(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "RUN_IDS", ["boolean_t", "bm25_t"])
    monkeypatch.setattr(pool, "git_state", lambda: {"commit": "abc"})
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_bytes(b'{"doc_id": "a"}\r\n{"doc_id": "b"}\r\n')  # as a Windows checkout would have it
    index_dir = tmp_path / "index"
    InvertedIndex.build({"a": ["x", "y"], "b": ["y"]}, tokenizer="t").save(index_dir / "t.json")
    queries_dir = _queries(tmp_path, _valid_files())
    engine = MetaEngine(index_dir)

    meta = pool.pool_metadata(engine, corpus, queries_dir)

    def lf_sha(path):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    assert meta["corpus"] == {
        "path": corpus.as_posix(),
        "sha256": hashlib.sha256(b'{"doc_id": "a"}\n{"doc_id": "b"}\n').hexdigest(),
        "num_docs": 2,
    }
    assert meta["indexes"] == {
        "t": {
            "path": (index_dir / "t.json").as_posix(),
            "sha256": lf_sha(index_dir / "t.json"),
            "num_docs": 2,
            "vocabulary_size": 2,
            "avgdl": 1.5,
        }
    }
    assert meta["queries"] == {
        "files": {p.as_posix(): lf_sha(p) for p in sorted(queries_dir.glob("*.tsv"))},
        "test": 4,
        "pilot_excluded": 4,
    }
    assert meta["bm25"] == load_config()["bm25"] and meta["git"] == {"commit": "abc"}
    assert pool.pool_metadata(engine, corpus, queries_dir) == meta


def test_read_queries_accepts_utf8_bom(tmp_path):
    d = _queries(tmp_path, {})
    (d / "sonika.tsv").write_bytes(("\ufeff" + HEADER + "so-01\tក\ttest\tc\ti\n").encode("utf-8"))
    assert [(r["qid"], r["query"]) for r in read_test_queries(d)] == [("so-01", "ក")]


# --- command line -------------------------------------------------------------------------------------------------


def _patch_main(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "RUN_IDS", ["boolean_t", "tfidf_t", "bm25_t"])
    monkeypatch.setattr(pool, "QUERIES_DIR", _queries(tmp_path, _valid_files()))
    monkeypatch.setattr(pool, "JUDGMENTS_DIR", tmp_path / "out")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "t.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(pool, "CORPUS_PATH", corpus)
    monkeypatch.setattr(pool, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(pool, "SearchEngine", lambda corpus_path, index_dir: FakeEngine())
    monkeypatch.setattr(pool, "pool_metadata", lambda engine, corpus_path, queries_dir: {"git": {"commit": "abc"}})
    return tmp_path / "out"


def test_main_refuses_existing_output_then_force_regenerates(tmp_path, monkeypatch, capsys):
    out = _patch_main(tmp_path, monkeypatch)
    assert pool.main([]) == 0
    first = _snapshot(out)

    sheet = out / "to_judge" / "gechty.tsv"
    _edit_sheet(sheet)
    edited = sheet.read_bytes()
    assert pool.main([]) == 1
    assert "already exists" in capsys.readouterr().err and sheet.read_bytes() == edited

    assert pool.main(["--force"]) == 0
    assert _snapshot(out) == first


def test_main_force_keeps_labeled_sheet(tmp_path, monkeypatch, capsys):
    out = _patch_main(tmp_path, monkeypatch)
    assert pool.main([]) == 0
    _label_sheet(out / "to_judge" / "gechty.tsv")
    before = _snapshot(out)
    assert pool.main(["--force"]) == 1
    err = capsys.readouterr().err
    assert "already have a rel label" in err and "judge_gechty.tsv" in err and "Traceback" not in err
    assert _snapshot(out) == before


def test_main_reports_invalid_queries(tmp_path, monkeypatch, capsys):
    out = _patch_main(tmp_path, monkeypatch)
    (pool.QUERIES_DIR / "sonika.tsv").write_text(HEADER + "so-01\tq\tdev\tc\ti\n", encoding="utf-8")
    assert pool.main([]) == 1
    assert "set must be one of" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("missing", "message"),
    [("corpus.jsonl", "corpus not found"), ("index/t.json", r"index not found: .*t\.json .*indexing\.build_index")],
)
def test_main_reports_missing_corpus_or_index(tmp_path, monkeypatch, capsys, missing, message):
    out = _patch_main(tmp_path, monkeypatch)
    (tmp_path / missing).unlink()
    assert pool.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "Traceback" not in err
    assert re.search(message, err)
    assert not out.exists()


def test_main_reports_assignment_error(tmp_path, monkeypatch, capsys):
    out = _patch_main(tmp_path, monkeypatch)
    for member in ("sivmey", "gechty"):  # two authors left: each query has only one possible judge
        (pool.QUERIES_DIR / f"{member}.tsv").unlink()
    assert pool.main([]) == 1
    err = capsys.readouterr().err
    assert "need 2 judges besides the author, only 1 available" in err and "Traceback" not in err
    assert not out.exists()


def test_sha256_ignores_crlf_line_endings(tmp_path):
    (tmp_path / "lf.tsv").write_bytes("qid\tquery\nso-01\tក\n".encode())
    (tmp_path / "crlf.tsv").write_bytes("qid\tquery\r\nso-01\tក\r\n".encode())
    assert pool._sha256(tmp_path / "lf.tsv") == pool._sha256(tmp_path / "crlf.tsv")
