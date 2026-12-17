"""Pool the top-k results of every run per test query and write blind judging sheets.

    python -m evaluation.pool            # data/judgments/to_judge/<member>.tsv + pool_methods.tsv

Each query goes to the two non-author judges with the lightest load, so every pair is judged twice.
pool_methods.tsv records which run returned each doc_id; do not open it before judging ends.
"""

import argparse
import csv
import random
import re
import sys
from pathlib import Path

from common.paths import JUDGMENTS_DIR, QUERIES_DIR
from evaluation.evaluate import RUN_IDS
from retrieval.search import SearchEngine

SEED = 13
K = 10
JUDGES_PER_QUERY = 2
SNIPPET_CHARS = 300

POOL_METHODS_PATH = JUDGMENTS_DIR / "pool_methods.tsv"
SHEET_FIELDS = ["qid", "query", "intent", "doc_id", "title", "snippet", "url", "rel"]
METHOD_FIELDS = ["qid", "run_id", "rank", "doc_id"]


def read_test_queries(queries_dir: Path = QUERIES_DIR) -> list[dict[str, str]]:
    """Test rows of every <member>.tsv, with the author added."""
    rows = []
    for path in sorted(queries_dir.glob("*.tsv")):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["set"] == "test":
                    rows.append({**row, "author": path.stem})
    return rows


def pool_query(results: dict[str, list[str]], seed: int, qid: str):
    """Merge runs (run_id -> ranked doc_ids) into a shuffled pool of unique doc_ids.

    URLs are unique in corpus_v1 (#12), so unique doc_ids also means unique URLs.
    Returns (pooled doc_ids, method rows).
    """
    method_rows = [
        {"qid": qid, "run_id": run_id, "rank": rank, "doc_id": doc_id}
        for run_id in sorted(results)
        for rank, doc_id in enumerate(results[run_id], start=1)
    ]
    pool = sorted({r["doc_id"] for r in method_rows})
    random.Random(f"{seed}-{qid}").shuffle(pool)
    return pool, method_rows


def assign_judges(sizes: dict[str, int], authors: dict[str, str], judges: list[str], seed: int) -> dict[str, list[str]]:
    """qid -> judges who did not write it. Greedy by load, then move queries from busiest to idlest judge."""
    rng = random.Random(seed)
    tiebreak = {j: rng.random() for j in judges}
    load = dict.fromkeys(judges, 0)
    assignment = {}
    for qid in sorted(sizes, key=lambda q: (-sizes[q], q)):
        candidates = sorted((j for j in judges if j != authors[qid]), key=lambda j: (load[j], tiebreak[j]))
        if len(candidates) < JUDGES_PER_QUERY:
            raise ValueError(f"{qid}: need {JUDGES_PER_QUERY} judges besides the author")
        assignment[qid] = candidates[:JUDGES_PER_QUERY]
        for j in assignment[qid]:
            load[j] += sizes[qid]

    # Each move strictly narrows the busiest-idlest gap, so this terminates.
    while True:
        hi = max(judges, key=lambda j: (load[j], tiebreak[j]))
        lo = min(judges, key=lambda j: (load[j], tiebreak[j]))
        gap = load[hi] - load[lo]
        movable = [
            q
            for q, chosen in assignment.items()
            if hi in chosen and lo not in chosen and authors[q] != lo and 0 < sizes[q] < gap
        ]
        if not movable:
            break
        q = min(movable, key=lambda q: (abs(gap - 2 * sizes[q]), q))
        assignment[q] = [lo if j == hi else j for j in assignment[q]]
        load[hi] -= sizes[q]
        load[lo] += sizes[q]
    return {q: sorted(chosen) for q, chosen in assignment.items()}


def snippet(doc: dict, n: int = SNIPPET_CHARS) -> str:
    text = re.sub(r"\s+", " ", doc.get("body_clean") or doc.get("body") or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + "…"


def _one_line(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _write_tsv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_pool(
    engine: SearchEngine, queries: list[dict[str, str]], k: int = K, seed: int = SEED, out_dir: Path = JUDGMENTS_DIR
) -> dict[str, int]:
    """Write the judging sheets and the method map. Returns pairs per judge."""
    pools, method_rows = {}, []
    for q in queries:
        results = {}
        for run_id in RUN_IDS:
            method, tokenizer = run_id.split("_", 1)
            results[run_id] = [doc_id for doc_id, _ in engine.rank(q["query"], method, tokenizer, k)]
        pools[q["qid"]], rows = pool_query(results, seed, q["qid"])
        method_rows.extend(rows)

    judges = sorted({q["author"] for q in queries})
    authors = {q["qid"]: q["author"] for q in queries}
    assignment = assign_judges({qid: len(p) for qid, p in pools.items()}, authors, judges, seed)

    sheets: dict[str, list[dict]] = {j: [] for j in judges}
    for q in queries:
        for doc_id in pools[q["qid"]]:
            doc = engine.docs.get(doc_id, {})
            row = {
                "qid": q["qid"],
                "query": q["query"],
                "intent": _one_line(q["intent"]),
                "doc_id": doc_id,
                "title": _one_line(doc.get("title")),
                "snippet": snippet(doc),
                "url": doc.get("url", ""),
                "rel": "",
            }
            for judge in assignment[q["qid"]]:
                sheets[judge].append(row)

    for judge, rows in sheets.items():
        _write_tsv(out_dir / "to_judge" / f"{judge}.tsv", SHEET_FIELDS, rows)
    _write_tsv(out_dir / POOL_METHODS_PATH.name, METHOD_FIELDS, method_rows)
    return {j: len(rows) for j, rows in sheets.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pool test-query results into blind judging sheets.")
    parser.add_argument("--k", type=int, default=K, help="results per run to pool")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    queries = read_test_queries()
    loads = build_pool(SearchEngine(), queries, args.k, args.seed)
    print(f"{len(queries)} test queries, runs: {', '.join(RUN_IDS)}")
    for judge, n in loads.items():
        print(f"  {judge}: {n} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
