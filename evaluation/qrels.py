"""Merge the four judgment files into one qrels file.
python -m evaluation.qrels disagreements   # kappa + writes disagreements.tsv
python -m evaluation.qrels qrels           # writes qrels.tsv
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

JUDGMENTS_DIR = Path("data/judgments")
JUDGES = ["judge_sonika", "judge_veysean", "judge_gechty", "judge_sivmey"]
DISAGREEMENTS_PATH = JUDGMENTS_DIR / "disagreements.tsv"
QRELS_PATH = JUDGMENTS_DIR / "qrels.tsv"
VALID_LABELS = {0, 1, 2}

# Extra columns copied from the judgment files so it is easier to decide by reading.
CONTEXT_COLS = ["query", "intent", "title", "snippet", "url"]

Pair = tuple[str, str]  # (qid, doc_id)


def clean(text: str) -> str:
    """Collapse tabs/newlines so a snippet stays on one TSV line."""
    return " ".join((text or "").split())


# ----------------- loading
def load_judgments(path: Path, meta: dict[Pair, dict[str, str]] | None = None) -> dict[Pair, int]:
    """Read one judgment file -> {(qid, doc_id): rel}. Validates every label.

    If `meta` is given, also stores the query/title/snippet/... of each pair in it.
    """
    labels: dict[Pair, int] = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for col in ("qid", "doc_id", "rel"):
            if col not in (reader.fieldnames or []):
                raise ValueError(f"{path}: missing column '{col}'")
        for line_no, row in enumerate(reader, start=2):
            key = (row["qid"].strip(), row["doc_id"].strip())
            raw = (row["rel"] or "").strip()
            try:
                rel = int(raw)
            except ValueError:
                raise ValueError(f"{path}:{line_no} rel={raw!r} is not an integer") from None
            if rel not in VALID_LABELS:
                raise ValueError(f"{path}:{line_no} rel={rel} is not 0/1/2")
            if key in labels:
                raise ValueError(f"{path}:{line_no} duplicate pair {key}")
            labels[key] = rel
            if meta is not None and key not in meta:
                meta[key] = {c: clean(row.get(c) or "") for c in CONTEXT_COLS}
    return labels


def load_all() -> tuple[dict[str, dict[Pair, int]], dict[Pair, dict[str, str]]]:
    meta: dict[Pair, dict[str, str]] = {}
    judgments = {j: load_judgments(JUDGMENTS_DIR / f"{j}.tsv", meta) for j in JUDGES}
    return judgments, meta


# ---------------------------------------------------------------- kappa
def cohen_kappa(a: list[int], b: list[int]) -> float:
    """Unweighted Cohen's kappa for two equal-length label lists."""
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum((ca[k] / n) * (cb[k] / n) for k in VALID_LABELS)
    if expected == 1.0:  # both judges used a single identical label
        return 1.0
    return (observed - expected) / (1 - expected)


def pairwise_kappas(
    judgments: dict[str, dict[Pair, int]],
) -> tuple[dict[tuple[str, str], tuple[float, int]], float]:
    """Kappa per judge pair (on shared pairs) and overall (all shared labels pooled)."""
    per_pair: dict[tuple[str, str], tuple[float, int]] = {}
    pooled_a: list[int] = []
    pooled_b: list[int] = []
    for j1, j2 in combinations(judgments, 2):
        shared = sorted(judgments[j1].keys() & judgments[j2].keys())
        a = [judgments[j1][k] for k in shared]
        b = [judgments[j2][k] for k in shared]
        per_pair[(j1, j2)] = (cohen_kappa(a, b), len(shared))
        pooled_a += a
        pooled_b += b
    return per_pair, cohen_kappa(pooled_a, pooled_b)


# ---------------------------------------------------------------- merging
def collect_labels(
    judgments: dict[str, dict[Pair, int]],
) -> dict[Pair, dict[str, int]]:
    by_pair: dict[Pair, dict[str, int]] = defaultdict(dict)
    for judge, labels in judgments.items():
        for key, rel in labels.items():
            by_pair[key][judge] = rel
    return by_pair


def write_disagreements(by_pair: dict[Pair, dict[str, int]], meta: dict[Pair, dict[str, str]]) -> int:
    # Keep any final_rel the team already filled in, so re-running never loses work.
    existing = load_resolutions()
    rows = []
    for key, labels in sorted(by_pair.items()):
        if len(set(labels.values())) > 1:
            qid, doc_id = key
            row = [qid, doc_id]
            row += [labels.get(j, "") for j in JUDGES]
            row.append(existing.get(key, ""))
            row += [meta.get(key, {}).get(c, "") for c in CONTEXT_COLS]
            rows.append(row)
    with DISAGREEMENTS_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "doc_id", *JUDGES, "final_rel", *CONTEXT_COLS])
        w.writerows(rows)
    kept = sum(1 for r in rows if r[2 + len(JUDGES)] != "")
    if kept:
        print(f"kept {kept} existing final_rel value(s)")
    return len(rows)


def load_resolutions() -> dict[Pair, int]:
    """Read the `final_rel` values the team filled in during the meeting."""
    resolved: dict[Pair, int] = {}
    if not DISAGREEMENTS_PATH.exists():
        return resolved
    with DISAGREEMENTS_PATH.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw = (row.get("final_rel") or "").strip()
            if raw == "":
                continue
            rel = int(raw)
            if rel not in VALID_LABELS:
                raise ValueError(f"final_rel={rel} for {row['qid']},{row['doc_id']} not 0/1/2")
            resolved[(row["qid"], row["doc_id"])] = rel
    return resolved


def build_final(by_pair: dict[Pair, dict[str, int]]) -> list[tuple[str, str, int]]:
    resolved = load_resolutions()
    final: list[tuple[str, str, int]] = []
    unresolved: list[Pair] = []
    for key, labels in sorted(by_pair.items()):
        values = set(labels.values())
        if len(values) == 1:
            rel = values.pop()
        elif key in resolved:
            rel = resolved[key]
        else:
            unresolved.append(key)
            continue
        final.append((key[0], key[1], rel))
    if unresolved:
        raise SystemExit(
            f"{len(unresolved)} disagreement(s) still have no final_rel in {DISAGREEMENTS_PATH}, e.g. {unresolved[:3]}"
        )
    return final


def write_final_qrels(rows: list[tuple[str, str, int]]) -> None:
    from evaluation.files import write_qrels

    # write_qrels expects {qid: {doc_id: rel}}, not a list of tuples
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for qid, doc_id, rel in rows:
        qrels[qid][doc_id] = rel

    write_qrels(QRELS_PATH, dict(qrels))


# ---------------------------------------------------------------- CLI
def main(argv: list[str]) -> None:
    step = (argv[1] if len(argv) > 1 else "disagreements").removesuffix(".tsv")
    judgments, meta = load_all()
    for judge, labels in judgments.items():
        print(f"{judge}: {len(labels)} labelled pairs")
    by_pair = collect_labels(judgments)

    per_pair, overall = pairwise_kappas(judgments)
    for (j1, j2), (k, n) in per_pair.items():
        print(f"kappa {j1} vs {j2}: {k:.2f} (n={n})")
    print(f"kappa overall = {overall:.2f}")

    if step == "disagreements":
        n = write_disagreements(by_pair, meta)
        print(f"wrote {n} disagreements to {DISAGREEMENTS_PATH}")
    elif step == "qrels":
        rows = build_final(by_pair)
        write_final_qrels(rows)
        print(f"wrote {len(rows)} qrels lines to {QRELS_PATH}")
    else:
        raise SystemExit("usage: python -m evaluation.qrels [disagreements|qrels]")


if __name__ == "__main__":
    main(sys.argv)
