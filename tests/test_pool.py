import csv
from collections import Counter

import evaluation.pool as pool
from evaluation.pool import assign_judges, build_pool, pool_query, read_test_queries, snippet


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
