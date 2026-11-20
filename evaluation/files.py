"""Read/write the evaluation files. Formats are documented in docs/data_dictionary.md.

All files are UTF-8 TSV with a header row.
    queries.tsv / pilot_queries.tsv : qid  query  description
    judge_<name>.tsv / qrels.tsv    : qid  doc_id  rel         (rel in {0, 1, 2})
    runs/<run_id>.tsv               : qid  doc_id  rank  score (rank starts at 1)
"""

import csv
from pathlib import Path

Run = dict[str, list[tuple[str, float]]]  # qid -> ranked [(doc_id, score)]
Qrels = dict[str, dict[str, int]]  # qid -> {doc_id: rel}


def _rows(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_queries(path: str | Path) -> dict[str, str]:
    return {row["qid"]: row["query"] for row in _rows(path)}


def read_qrels(path: str | Path) -> Qrels:
    qrels: Qrels = {}
    for row in _rows(path):
        rel = int(row["rel"])
        if rel not in (0, 1, 2):
            raise ValueError(f"{path}: rel must be 0, 1 or 2, got {rel} for {row['qid']}/{row['doc_id']}")
        qrels.setdefault(row["qid"], {})[row["doc_id"]] = rel
    return qrels


def write_qrels(path: str | Path, qrels: Qrels) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "doc_id", "rel"])
        for qid in sorted(qrels):
            for doc_id in sorted(qrels[qid]):
                w.writerow([qid, doc_id, qrels[qid][doc_id]])


def read_run(path: str | Path) -> Run:
    run: Run = {}
    for row in sorted(_rows(path), key=lambda r: (r["qid"], int(r["rank"]))):
        run.setdefault(row["qid"], []).append((row["doc_id"], float(row["score"])))
    return run


def write_run(path: str | Path, run: Run) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "doc_id", "rank", "score"])
        for qid in sorted(run):
            for rank, (doc_id, score) in enumerate(run[qid], start=1):
                w.writerow([qid, doc_id, rank, f"{score:.6f}"])
