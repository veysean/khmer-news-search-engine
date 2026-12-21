"""Run every method on the TEST queries once and score the runs against qrels (#30).

    python -m evaluation.evaluate run [--force]    # data/runs/<run_id>.tsv, top 10 per test query
    python -m evaluation.evaluate score [--force]  # results/results_table.csv, results/per_query.csv,
                                                   # docs/analysis/results.md

Run ids are "<method>_<tokenizer>", e.g. bm25_khmernltk. Runs use SearchEngine.rank(..., k=10), the same call the
pool used, so every retrieved document has a judgment (Boolean: its 10 newest results, see docs/judging_guide.md).
Metrics: nDCG@10 (graded), P@10 and MRR@10 (relevant = rel >= 1), macro-averaged over the test queries.
Pilot queries are never run or scored here. Existing outputs are only replaced with --force.
"""

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from common.paths import CORPUS_PATH, INDEX_DIR, QRELS_PATH, QUERIES_DIR, ROOT, RUNS_DIR
from evaluation.files import Qrels, Run, read_qrels, read_run, write_run
from evaluation.metrics import ndcg_at_k, precision_at_k, reciprocal_rank, relevant_set
from preprocessing.config import load_config
from preprocessing.tokenization import TOKENIZER_NAMES
from retrieval.search import METHODS

RUN_IDS = [f"{m}_{t}" for m in METHODS for t in TOKENIZER_NAMES]
K = 10
METRICS = ("ndcg_at_10", "p_at_10", "mrr_at_10")
METRIC_NAMES = {"ndcg_at_10": "nDCG@10", "p_at_10": "P@10", "mrr_at_10": "MRR@10"}

RESULTS_DIR = ROOT / "results"
RESULTS_TABLE_PATH = RESULTS_DIR / "results_table.csv"
PER_QUERY_PATH = RESULTS_DIR / "per_query.csv"
REPORT_PATH = ROOT / "docs" / "analysis" / "results.md"


class EvaluationError(ValueError):
    """Invalid or inconsistent evaluation inputs; nothing has been written."""


def run_path(run_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    return Path(runs_dir) / f"{run_id}.tsv"


def _check_new(paths: Sequence[Path], force: bool, what: str) -> None:
    existing = [p for p in paths if p.exists()]
    if existing and not force:
        raise FileExistsError(f"{what} already exist (rerun with --force): " + ", ".join(map(str, existing)))


def _shown(items: Sequence, n: int = 5) -> str:
    return ", ".join(map(str, items[:n])) + (", ..." if len(items) > n else "")


def load_test_queries(queries_dir: Path = QUERIES_DIR) -> dict[str, str]:
    """qid -> query for the test rows of every data/queries/<member>.tsv."""
    from evaluation.pool import read_test_queries  # lazy: evaluation.pool imports RUN_IDS from here

    queries = {q["qid"]: q["query"] for q in read_test_queries(queries_dir)}
    if not queries:
        raise EvaluationError(f"no test queries in {queries_dir}")
    return queries


# --- run ----------------------------------------------------------------------------------------------------------


def make_runs(engine, queries: Mapping[str, str], run_ids: Sequence[str] = RUN_IDS, k: int = K) -> dict[str, Run]:
    """run_id -> {qid: [(doc_id, score)]}, top k of SearchEngine.rank for every test query."""
    runs = {}
    for run_id in run_ids:
        method, tokenizer = run_id.split("_", 1)
        runs[run_id] = {qid: engine.rank(query, method, tokenizer, k) for qid, query in queries.items()}
    return runs


def write_runs(runs: Mapping[str, Run], runs_dir: Path = RUNS_DIR, force: bool = False) -> list[Path]:
    paths = [run_path(run_id, runs_dir) for run_id in runs]
    _check_new(paths, force, "run files")
    for run_id, run in runs.items():
        write_run(run_path(run_id, runs_dir), run)
    return paths


# --- score --------------------------------------------------------------------------------------------------------


def check_qrels(qrels: Qrels, qids: set[str]) -> None:
    """qrels must cover exactly the test queries (no pilot or unknown qids)."""
    extra = sorted(set(qrels) - qids)
    if extra:
        raise EvaluationError(f"qrels contain qid(s) that are not test queries: {_shown(extra)}")
    absent = sorted(qids - set(qrels))
    if absent:
        raise EvaluationError(f"qrels have no labels for test qid(s): {_shown(absent)}")


def check_runs(runs: Mapping[str, Run], qrels: Qrels, qids: set[str], k: int = K) -> None:
    """Every doc in every run's top k must have a final label; a missing label would silently count as 0."""
    unknown = sorted({f"{run_id}/{qid}" for run_id, run in runs.items() for qid in run if qid not in qids})
    if unknown:
        raise EvaluationError(f"run(s) contain qid(s) that are not test queries: {_shown(unknown)}")
    missing = sorted(
        {
            f"{qid}/{doc_id}"
            for run in runs.values()
            for qid, ranked in run.items()
            for doc_id, _ in ranked[:k]
            if doc_id not in qrels.get(qid, {})
        }
    )
    if missing:
        raise EvaluationError(
            f"{len(missing)} retrieved pair(s) have no label in qrels: {_shown(missing)}. "
            "The runs no longer match the judged pool (e.g. BM25 parameters changed); regenerate the pool and judge."
        )


def query_scores(ranked: Sequence[str], grades: Mapping[str, int], k: int = K) -> dict[str, float]:
    relevant = relevant_set(grades)
    return {
        "ndcg_at_10": ndcg_at_k(ranked, grades, k),
        "p_at_10": precision_at_k(ranked, relevant, k),
        "mrr_at_10": reciprocal_rank(ranked, relevant, k),
    }


def score_runs(runs: Mapping[str, Run], qrels: Qrels, k: int = K) -> dict[str, dict[str, dict[str, float]]]:
    """run_id -> qid -> metric -> value, over every qid in qrels (a query a run returned nothing for scores 0)."""
    return {
        run_id: {qid: query_scores([d for d, _ in run.get(qid, [])], qrels[qid], k) for qid in sorted(qrels)}
        for run_id, run in runs.items()
    }


def mean_scores(per_query: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict[str, dict[str, float]]:
    return {
        run_id: {m: sum(s[m] for s in by_qid.values()) / len(by_qid) for m in METRICS}
        for run_id, by_qid in per_query.items()
    }


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def table_rows(means: Mapping[str, Mapping[str, float]], n_queries: int) -> list[dict]:
    return [
        {
            "run_id": run_id,
            "method": run_id.split("_", 1)[0],
            "tokenizer": run_id.split("_", 1)[1],
            "queries": n_queries,
            **{m: f"{v[m]:.4f}" for m in METRICS},
        }
        for run_id, v in means.items()
    ]


def per_query_rows(per_query: Mapping[str, Mapping[str, Mapping[str, float]]], qrels: Qrels) -> list[dict]:
    return [
        {
            "qid": qid,
            "run_id": run_id,
            "relevant": len(relevant_set(qrels[qid])),
            **{m: f"{by_qid[qid][m]:.4f}" for m in METRICS},
        }
        for qid in sorted(qrels)
        for run_id, by_qid in per_query.items()
    ]


def render_report(
    means: Mapping[str, Mapping[str, float]],
    per_query: Mapping[str, Mapping[str, Mapping[str, float]]],
    qrels: Qrels,
    runs: Mapping[str, Run],
    bm25: Mapping[str, float],
) -> str:
    qids = sorted(qrels)
    grades = [rel for g in qrels.values() for rel in g.values()]
    no_relevant = [q for q in qids if not relevant_set(qrels[q])]
    header = "| Run | " + " | ".join(METRIC_NAMES[m] for m in METRICS) + " |"
    out = [
        "# Evaluation results (#30)",
        "",
        "> Generated by `python -m evaluation.evaluate score`. Rerun the command instead of editing numbers by hand.",
        "",
        "## Setup",
        "",
        f"- **Queries:** {len(qids)} test queries. Pilot queries were used only for BM25 tuning (#31).",
        f"- **Judgments:** `data/judgments/qrels.tsv`, {len(grades)} pairs: {grades.count(2)} × 2, "
        f"{grades.count(1)} × 1, {grades.count(0)} × 0. Every retrieved document has a label (checked).",
        f"- **Runs:** top {K} per query from `SearchEngine.rank`; BM25 k1 = {bm25['k1']}, b = {bm25['b']}. "
        "Boolean results are unranked, so its top 10 are its 10 newest matches, exactly as pooled.",
        "- **Metrics:** nDCG@10 uses the graded labels (linear gain); P@10 and MRR@10 count rel ≥ 1 as relevant. "
        "All are macro-averaged over the test queries.",
        "",
        "## Results",
        "",
        header,
        "|---|" + "---|" * len(METRICS),
    ]
    best = {m: max(v[m] for v in means.values()) for m in METRICS}
    for run_id, v in means.items():
        cells = [f"**{v[m]:.4f}**" if v[m] == best[m] else f"{v[m]:.4f}" for m in METRICS]
        out.append(f"| {run_id} | " + " | ".join(cells) + " |")
    out += ["", "Bold: best per metric. Per-query values: `results/per_query.csv`.", ""]

    empty = {run_id: sum(not run.get(q) for q in qids) for run_id, run in runs.items()}
    notes = [
        f"- {run_id} returned no results for {n} quer{'y' if n == 1 else 'ies'}." for run_id, n in empty.items() if n
    ]
    if no_relevant:
        notes.append(
            f"- No relevant document was found by any method for: {', '.join(no_relevant)}. These queries score 0 "
            "for every run, which lowers all means equally."
        )
    if notes:
        out += ["## Notes", "", *notes, ""]
    return "\n".join(out)


def write_results(
    per_query: Mapping[str, Mapping[str, Mapping[str, float]]],
    qrels: Qrels,
    runs: Mapping[str, Run],
    bm25: Mapping[str, float],
    force: bool = False,
    table_path: Path = RESULTS_TABLE_PATH,
    per_query_path: Path = PER_QUERY_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, dict[str, float]]:
    _check_new([table_path, per_query_path, report_path], force, "results")
    means = mean_scores(per_query)
    _write_csv(table_path, ["run_id", "method", "tokenizer", "queries", *METRICS], table_rows(means, len(qrels)))
    _write_csv(per_query_path, ["qid", "run_id", "relevant", *METRICS], per_query_rows(per_query, qrels))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(means, per_query, qrels, runs, bm25), encoding="utf-8", newline="\n")
    return means


def read_runs(run_ids: Sequence[str] = RUN_IDS, runs_dir: Path = RUNS_DIR) -> dict[str, Run]:
    missing = [str(run_path(r, runs_dir)) for r in run_ids if not run_path(r, runs_dir).is_file()]
    if missing:
        raise EvaluationError(f"run file(s) not found: {', '.join(missing)}; run `python -m evaluation.evaluate run`")
    return {run_id: read_run(run_path(run_id, runs_dir)) for run_id in run_ids}


# --- command line -------------------------------------------------------------------------------------------------


def cmd_run(force: bool) -> int:
    from evaluation.pool import require_inputs
    from retrieval.search import SearchEngine

    _check_new([run_path(r) for r in RUN_IDS], force, "run files")
    queries = load_test_queries()
    require_inputs(CORPUS_PATH, INDEX_DIR)
    paths = write_runs(make_runs(SearchEngine(CORPUS_PATH, INDEX_DIR), queries), force=force)
    print(f"{len(queries)} test queries x {len(RUN_IDS)} runs, top {K}")
    for path in paths:
        print(f"  wrote {path}")
    return 0


def cmd_score(force: bool) -> int:
    _check_new([RESULTS_TABLE_PATH, PER_QUERY_PATH, REPORT_PATH], force, "results")
    if not QRELS_PATH.is_file():
        raise EvaluationError(f"{QRELS_PATH} not found; merge the judgments first (#29)")
    qids = set(load_test_queries())
    qrels = read_qrels(QRELS_PATH)
    check_qrels(qrels, qids)
    runs = read_runs()
    check_runs(runs, qrels, qids)
    means = write_results(score_runs(runs, qrels), qrels, runs, load_config()["bm25"], force)
    print(f"{'run':<20}" + "".join(f"{METRIC_NAMES[m]:>10}" for m in METRICS))
    for run_id, v in means.items():
        print(f"{run_id:<20}" + "".join(f"{v[m]:>10.4f}" for m in METRICS))
    print(f"wrote {RESULTS_TABLE_PATH}, {PER_QUERY_PATH} and {REPORT_PATH}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from evaluation.pool import PoolError

    parser = argparse.ArgumentParser(description="Run and score every method on the test queries (#30).")
    parser.add_argument("step", choices=["run", "score"])
    parser.add_argument("--force", action="store_true", help="overwrite existing run or result files")
    args = parser.parse_args(argv)
    try:
        return cmd_run(args.force) if args.step == "run" else cmd_score(args.force)
    except (EvaluationError, PoolError, FileExistsError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
