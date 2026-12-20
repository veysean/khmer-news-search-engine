"""Tune BM25 k1 and b on the PILOT queries only (#31). Test queries and data/judgments/qrels.tsv are never read.

    python -m evaluation.tune_bm25 pool [--force]   # blind sheets for the union of all 12 configs' top 10
    python -m evaluation.tune_bm25 merge            # two judges per pair -> adjudication.tsv, pilot_qrels.tsv
    python -m evaluation.tune_bm25 score [--force]  # nDCG@10 per pilot query and config -> results TSV

Grid: k1 in {0.9, 1.2, 1.5, 2.0} x b in {0.5, 0.75, 0.9}. k1 and b are applied at query time, so every config
ranks the same pilot queries, analyzed once with the same tokenizer, against the same index; nothing is rebuilt.

Files (under data/judgments/pilot/ unless noted):
    to_judge/<member>.tsv   blank blind sheets, written by `pool` (a sheet with any rel filled is never overwritten)
    pool_methods.tsv        config -> rank -> doc_id (do not open while judging)
    pool_manifest.json      what the pool was built from; `score` refuses to run if those inputs changed
    judge_<member>.tsv      completed sheets: human work, never written by this script
    adjudication.tsv        pairs the two judges disagree on; the team fills `rel`; decisions survive reruns
    ../pilot_qrels.tsv      final labels, written by `merge`; an existing file is never silently overwritten
    data/runs/bm25_tuning.tsv, written by `score`; summarized in docs/analysis/bm25_tuning.md

Selection: the highest macro-mean nDCG@10 over the pilot queries wins. If the default (1.2, 0.75) ties for the
best score the default is kept; if several non-default configs tie, no unique winner is reported.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from common.jsonl import read_jsonl
from common.paths import CORPUS_PATH, INDEX_DIR, JUDGMENTS_DIR, QRELS_PATH, QUERIES_DIR, RUNS_DIR
from evaluation import pool
from evaluation.files import Qrels, read_qrels, write_qrels
from evaluation.metrics import ndcg_at_k
from indexing.inverted_index import InvertedIndex
from preprocessing.config import load_config
from preprocessing.tokenization import analyze
from retrieval.bm25 import BM25Retriever

K1_GRID = (0.9, 1.2, 1.5, 2.0)
B_GRID = (0.5, 0.75, 0.9)
DEFAULT = (1.2, 0.75)
CONFIGS = tuple((k1, b) for k1 in K1_GRID for b in B_GRID)
K = 10
TOKENIZER = "khmernltk"
EXPECTED_PILOT_QUERIES = 12
TIE_TOL = 1e-12  # mean nDCG@10 values closer than this are a tie (floating-point noise only)

PILOT_DIR = JUDGMENTS_DIR / "pilot"
PILOT_QRELS_PATH = JUDGMENTS_DIR / "pilot_qrels.tsv"
ADJUDICATION_NAME = "adjudication.tsv"
RESULTS_PATH = RUNS_DIR / "bm25_tuning.tsv"

ADJUDICATION_FIELDS = [
    "qid",
    "query",
    "intent",
    "doc_id",
    "title",
    "url",
    "judge_a",
    "rel_a",
    "judge_b",
    "rel_b",
    "rel",
]
RESULT_FIELDS = ["qid", "k1", "b", "ndcg_at_10"]
RELS = ("0", "1", "2")

Config = tuple[float, float]
Pair = tuple[str, str]  # (qid, doc_id)
Labels = dict[Pair, tuple[tuple[str, int], tuple[str, int]]]  # pair -> ((judge_a, rel_a), (judge_b, rel_b))


class TuneError(ValueError):
    """Invalid pilot inputs, or a refused write. The failing step has written nothing."""


# --- guards and small helpers -------------------------------------------------------------------------------------


def _check_pilot_dir(pilot_dir: Path) -> None:
    """Pilot files live in their own directory so they can never replace the test pool's files."""
    if Path(pilot_dir).resolve() == JUDGMENTS_DIR.resolve():
        raise TuneError(f"pilot outputs must not be written to the test judgments directory {JUDGMENTS_DIR}")


def _check_pilot_qrels_path(path: Path) -> None:
    if Path(path).resolve() == QRELS_PATH.resolve() or not Path(path).name.startswith("pilot_"):
        raise TuneError(f"pilot labels must go to a pilot_*.tsv file, never to {Path(path).name}")


def run_id(config: Config) -> str:
    return f"bm25_k1={config[0]}_b={config[1]}"


def _fmt(config: Config) -> str:
    return f"k1={config[0]}, b={config[1]}"


def _shown(items: Sequence, n: int = 5) -> str:
    return ", ".join(str(i) for i in items[:n]) + (", ..." if len(items) > n else "")


def _read_tsv(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    """Rows of a human-editable TSV (a BOM is accepted). Raises TuneError on missing columns or ragged rows."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise TuneError(f"{path}: missing column(s) {', '.join(missing)}")
        rows = []
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise TuneError(f"{path}:{reader.line_num}: expected {len(reader.fieldnames)} tab-separated fields")
            rows.append(row)
    return rows


def _parse_rel(value: str, where: str) -> int:
    value = value.strip()
    if value not in RELS:
        raise TuneError(f"{where}: rel must be 0, 1 or 2, got {value!r}")
    return int(value)


# --- queries, inputs and ranking ----------------------------------------------------------------------------------


def pilot_queries(queries_dir: Path = QUERIES_DIR) -> list[dict[str, str]]:
    """Pilot rows of every <member>.tsv (validated by pool.read_query_rows). Test rows are dropped here."""
    rows = [r for r in pool.read_query_rows(queries_dir) if r["set"] == "pilot"]
    if not rows:
        raise TuneError(f"no pilot queries in {queries_dir}")
    return rows


def tokenize_queries(queries: Sequence[Mapping[str, str]], tokenizer: str = TOKENIZER) -> dict[str, list[str]]:
    """Analyze each pilot query once; every config then ranks exactly these tokens."""
    return {q["qid"]: list(analyze(q["query"], tokenizer)) for q in queries}


def rank_grid(
    index: InvertedIndex, tokens: Mapping[str, Sequence[str]], k: int = K, configs: Sequence[Config] = CONFIGS
) -> dict[str, dict[Config, list[str]]]:
    """qid -> config -> top-k doc_ids. One index object, one token list per query, only k1 and b vary."""
    retrievers = {c: BM25Retriever(index, k1=c[0], b=c[1]) for c in configs}
    return {qid: {c: [d for d, _ in r.search(toks, k)] for c, r in retrievers.items()} for qid, toks in tokens.items()}


def input_fingerprint(
    index: InvertedIndex,
    index_path: Path,
    corpus_path: Path,
    queries: Sequence[Mapping[str, str]],
    tokens: Mapping[str, Sequence[str]],
) -> dict:
    """Everything the scores depend on. Stored in the pool manifest; `score` refuses to run if it changed."""
    return {
        "corpus": {"path": pool._rel(corpus_path), "sha256": pool._sha256(corpus_path)},
        "index": {
            "tokenizer": TOKENIZER,
            "path": pool._rel(index_path),
            "sha256": pool._sha256(index_path),
            "num_docs": index.num_docs,
            "avgdl": round(index.avgdl, 6),
        },
        "pilot_queries": [{"qid": q["qid"], "query": q["query"], "tokens": list(tokens[q["qid"]])} for q in queries],
        "grid": {"k1": list(K1_GRID), "b": list(B_GRID), "default": list(DEFAULT), "k": K},
    }


def verify_fingerprint(manifest: Mapping, current: Mapping) -> None:
    recorded = manifest.get("inputs")
    if recorded is None:
        raise TuneError("pilot pool manifest has no 'inputs' section; regenerate the pilot pool")
    changed = sorted(key for key in set(recorded) | set(current) if recorded.get(key) != current.get(key))
    if changed:
        raise TuneError(
            f"inputs changed since the pilot pool was built ({', '.join(changed)}); the judgments no longer "
            "match what the configurations retrieve. Rebuild the pilot pool and judge the new pairs."
        )


# --- pool ---------------------------------------------------------------------------------------------------------


def build_pilot_pool(
    docs: Mapping[str, dict],
    queries: Sequence[Mapping[str, str]],
    rankings: Mapping[str, Mapping[Config, list[str]]],
    pilot_dir: Path = PILOT_DIR,
    seed: int = pool.SEED,
    force: bool = False,
    metadata: dict | None = None,
) -> dict[str, int]:
    """Pool the union of every config's top k per pilot query into blind sheets (two non-author judges per query).

    Uses pool.check_outputs with out_dir=pilot_dir: only pilot_dir/to_judge/*.tsv, pool_methods.tsv and
    pool_manifest.json may be written, judge_* / pilot_* / qrels.tsv never, and a sheet holding any label is never
    overwritten, even with force. Returns pairs per judge.
    """
    _check_pilot_dir(pilot_dir)
    if any(q.get("set") != "pilot" for q in queries):
        raise TuneError("only pilot queries may be pooled for BM25 tuning")
    judges = sorted({q["author"] for q in queries})
    pool.check_outputs(pool.output_paths(judges, pilot_dir), pilot_dir, force)

    pools, method_rows = {}, []
    for q in queries:
        results = {run_id(c): ids for c, ids in rankings[q["qid"]].items()}
        pools[q["qid"]], rows = pool.pool_query(results, seed, q["qid"])
        method_rows.extend(rows)

    missing = [f"{qid}/{doc_id}" for qid, ids in pools.items() for doc_id in ids if doc_id not in docs]
    if missing:
        raise TuneError(f"{len(missing)} pooled document(s) missing from the corpus: {_shown(missing)}")

    authors = {q["qid"]: q["author"] for q in queries}
    assignment = pool.assign_judges({qid: len(p) for qid, p in pools.items()}, authors, judges, seed)

    sheets: dict[str, list[dict]] = {j: [] for j in judges}
    for q in queries:
        for doc_id in pools[q["qid"]]:
            doc = docs[doc_id]
            row = {
                "qid": q["qid"],
                "query": q["query"],
                "intent": pool._one_line(q["intent"]),
                "doc_id": doc_id,
                "title": pool._one_line(doc.get("title")),
                "snippet": pool.snippet(doc),
                "url": doc.get("url", ""),
                "rel": "",
            }
            for judge in assignment[q["qid"]]:
                sheets[judge].append(row)

    loads = {j: len(rows) for j, rows in sheets.items()}
    manifest = {
        **(metadata or {}),
        "generator": "evaluation.tune_bm25",
        "params": {
            "k": K,
            "seed": seed,
            "judges_per_query": pool.JUDGES_PER_QUERY,
            "snippet_chars": pool.SNIPPET_CHARS,
            "run_ids": [run_id(c) for c in CONFIGS],
        },
        "pool": {
            "pilot_queries": len(queries),
            "pairs": sum(len(p) for p in pools.values()),
            "pairs_per_query": {qid: len(p) for qid, p in sorted(pools.items())},
            "pairs_per_judge": loads,
            "queries_per_judge": {j: sum(j in chosen for chosen in assignment.values()) for j in judges},
        },
    }

    for judge, rows in sheets.items():
        pool._write_tsv(pilot_dir / pool.TO_JUDGE_DIRNAME / f"{judge}.tsv", pool.SHEET_FIELDS, rows)
    pool._write_tsv(pilot_dir / pool.POOL_METHODS_PATH.name, pool.METHOD_FIELDS, method_rows)
    pool._write_json(pilot_dir / pool.POOL_MANIFEST_PATH.name, manifest)
    return loads


# --- merge: judgments, agreement, adjudication ----------------------------------------------------------------------


def read_assignments(pilot_dir: Path) -> tuple[dict[Pair, dict[str, str]], dict[Pair, list[str]]]:
    """From the blank sheets: pair -> sheet row (query, title, ...) and pair -> the judges it was given to."""
    sheets = sorted((Path(pilot_dir) / pool.TO_JUDGE_DIRNAME).glob("*.tsv"))
    if not sheets:
        raise TuneError(f"no pilot sheets in {Path(pilot_dir) / pool.TO_JUDGE_DIRNAME}; run `pool` first")
    info: dict[Pair, dict[str, str]] = {}
    judges_of: dict[Pair, list[str]] = {}
    for sheet in sheets:
        for row in _read_tsv(sheet, ("qid", "doc_id")):
            pair = (row["qid"], row["doc_id"])
            if sheet.stem in judges_of.get(pair, []):
                raise TuneError(f"{sheet}: {pair[0]}/{pair[1]} appears twice")
            judges_of.setdefault(pair, []).append(sheet.stem)
            info.setdefault(pair, row)
    wrong = sorted(f"{q}/{d}" for (q, d), js in judges_of.items() if len(js) != pool.JUDGES_PER_QUERY)
    if wrong:
        raise TuneError(f"{len(wrong)} pair(s) not assigned to exactly {pool.JUDGES_PER_QUERY} judges: {_shown(wrong)}")
    return info, judges_of


def read_judge_sheet(path: Path, expected: set[Pair]) -> dict[Pair, int]:
    """Labels of one completed sheet. It must hold exactly the pairs assigned to that judge, each labelled 0/1/2."""
    labels: dict[Pair, int] = {}
    for i, row in enumerate(_read_tsv(path, ("qid", "doc_id", "rel")), start=2):
        pair = (row["qid"], row["doc_id"])
        where = f"{path.name}:{i}: {pair[0]}/{pair[1]}"
        if pair not in expected:
            raise TuneError(f"{where}: pair was not assigned to this judge")
        if pair in labels:
            raise TuneError(f"{where}: labelled twice")
        labels[pair] = _parse_rel(row["rel"], where)
    absent = sorted(f"{q}/{d}" for q, d in expected - labels.keys())
    if absent:
        raise TuneError(f"{path.name}: {len(absent)} assigned pair(s) missing: {_shown(absent)}")
    return labels


def collect_judgments(pilot_dir: Path) -> tuple[dict[Pair, dict[str, str]], Labels]:
    """Both judges' labels for every pooled pair. Fails if any completed sheet is missing or incomplete."""
    info, judges_of = read_assignments(pilot_dir)
    expected: dict[str, set[Pair]] = {}
    for pair, judges in judges_of.items():
        for judge in judges:
            expected.setdefault(judge, set()).add(pair)
    missing = [f"judge_{j}.tsv" for j in sorted(expected) if not (Path(pilot_dir) / f"judge_{j}.tsv").is_file()]
    if missing:
        raise TuneError(f"completed pilot sheet(s) missing in {pilot_dir}: {', '.join(missing)}")
    by_judge = {j: read_judge_sheet(Path(pilot_dir) / f"judge_{j}.tsv", pairs) for j, pairs in expected.items()}
    labels: Labels = {}
    for pair, judges in sorted(judges_of.items()):
        a, b = sorted(judges)
        labels[pair] = ((a, by_judge[a][pair]), (b, by_judge[b][pair]))
    return info, labels


def exact_agreement(pairs: Sequence[tuple[int, int]]) -> float | None:
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def cohen_kappa(pairs: Sequence[tuple[int, int]]) -> float | None:
    """Cohen's kappa = (po - pe) / (1 - pe). None when undefined: no pairs, or pe == 1 (both raters always used
    one and the same category, so chance agreement is already perfect)."""
    po = exact_agreement(pairs)
    if po is None:
        return None
    n = len(pairs)
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(first[c] * second[c] for c in first.keys() | second.keys()) / (n * n)
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1 - pe)


def agreement_stats(labels: Labels) -> dict:
    """Exact agreement and Cohen's kappa on the 0/1/2 grades and on relevant (rel >= 1) vs not relevant.

    Pooled over all pairs; rater A is the alphabetically first of the pair's two judges. Judge pairs differ across
    queries, so this is a pooled two-rater kappa, not a per-judge-pair one.
    """
    graded = [(ra, rb) for (_, ra), (_, rb) in labels.values()]
    binary = [(int(a >= 1), int(b >= 1)) for a, b in graded]
    return {
        "pairs": len(graded),
        "graded": {"agreement": exact_agreement(graded), "kappa": cohen_kappa(graded)},
        "binary": {"agreement": exact_agreement(binary), "kappa": cohen_kappa(binary)},
    }


def disagreement_rows(labels: Labels, info: Mapping[Pair, Mapping[str, str]]) -> list[dict[str, str]]:
    rows = []
    for pair, ((ja, ra), (jb, rb)) in sorted(labels.items()):
        if ra == rb:
            continue
        sheet = info[pair]
        rows.append(
            {
                "qid": pair[0],
                "query": sheet.get("query", ""),
                "intent": sheet.get("intent", ""),
                "doc_id": pair[1],
                "title": sheet.get("title", ""),
                "url": sheet.get("url", ""),
                "judge_a": ja,
                "rel_a": str(ra),
                "judge_b": jb,
                "rel_b": str(rb),
                "rel": "",
            }
        )
    return rows


def read_adjudication(path: Path) -> list[dict[str, str]]:
    rows = _read_tsv(path, ADJUDICATION_FIELDS)
    seen = set()
    for i, row in enumerate(rows, start=2):
        pair = (row["qid"], row["doc_id"])
        if pair in seen:
            raise TuneError(f"{path.name}:{i}: {pair[0]}/{pair[1]} appears twice")
        seen.add(pair)
        if row["rel"].strip():
            _parse_rel(row["rel"], f"{path.name}:{i}: {pair[0]}/{pair[1]}")
    return rows


def reconcile_adjudication(new_rows: list[dict[str, str]], existing: Sequence[Mapping[str, str]]) -> list[dict]:
    """Carry every human decision in `existing` over to `new_rows`. A decision is never dropped or changed:
    if its pair is no longer a disagreement, or either judge's label changed since, this raises instead."""
    by_pair = {(r["qid"], r["doc_id"]): r for r in new_rows}
    for old in existing:
        rel = old["rel"].strip()
        if not rel:
            continue
        pair = (old["qid"], old["doc_id"])
        new = by_pair.get(pair)
        key = ("judge_a", "rel_a", "judge_b", "rel_b")
        if new is None or any(old[c].strip() != new[c] for c in key):
            raise TuneError(
                f"{ADJUDICATION_NAME}: {pair[0]}/{pair[1]} was adjudicated as {rel}, but the judges' labels changed "
                "since. The decision was not applied or removed; review the row and delete it by hand if obsolete."
            )
        new["rel"] = rel
    return new_rows


def final_qrels(labels: Labels, adjudication: Sequence[Mapping[str, str]]) -> tuple[Qrels, list[Pair]]:
    """Agreed labels, plus human decisions for disagreements. Returns (qrels, pairs still awaiting a decision)."""
    decisions = {(r["qid"], r["doc_id"]): int(r["rel"]) for r in adjudication if r["rel"].strip()}
    qrels: Qrels = {}
    pending: list[Pair] = []
    for pair, ((_, ra), (_, rb)) in sorted(labels.items()):
        if ra == rb:
            rel = ra
        elif pair in decisions:
            rel = decisions[pair]
        else:
            pending.append(pair)
            continue
        qrels.setdefault(pair[0], {})[pair[1]] = rel
    return qrels, pending


@dataclass
class MergeResult:
    agreement: dict
    disagreements: int
    pending: list[Pair] = field(default_factory=list)
    qrels_status: str = "not written"  # "written", "unchanged" or "not written"


def resolve_labels(pilot_dir: Path) -> tuple[dict, list[dict], Qrels, list[Pair]]:
    """Read-only: agreement, adjudication rows (decisions preserved), final qrels and pending pairs."""
    info, labels = collect_judgments(pilot_dir)
    adj_path = Path(pilot_dir) / ADJUDICATION_NAME
    existing = read_adjudication(adj_path) if adj_path.exists() else []
    rows = reconcile_adjudication(disagreement_rows(labels, info), existing)
    qrels, pending = final_qrels(labels, rows)
    return agreement_stats(labels), rows, qrels, pending


def merge(pilot_dir: Path = PILOT_DIR, qrels_path: Path = PILOT_QRELS_PATH) -> MergeResult:
    """Write adjudication.tsv (disagreements, decisions kept) and, once nothing is pending, pilot_qrels.tsv.

    Judge sheets are only read. An existing pilot_qrels.tsv is never overwritten with different labels.
    Everything is validated before anything is written.
    """
    _check_pilot_dir(pilot_dir)
    _check_pilot_qrels_path(qrels_path)
    agreement, rows, qrels, pending = resolve_labels(pilot_dir)
    qrels_exists = Path(qrels_path).exists()
    if not pending and qrels_exists and read_qrels(qrels_path) != qrels:
        raise TuneError(
            f"{qrels_path} exists and differs from the merged judgments; refusing to overwrite it. "
            "Check what changed; delete the file by hand only if the new labels are correct."
        )

    adj_path = Path(pilot_dir) / ADJUDICATION_NAME
    if rows or adj_path.exists():
        pool._write_tsv(adj_path, ADJUDICATION_FIELDS, rows)
    result = MergeResult(agreement, len(rows), pending)
    if not pending:
        if not qrels_exists:
            write_qrels(qrels_path, qrels)
        result.qrels_status = "unchanged" if qrels_exists else "written"
    return result


# --- score and select -----------------------------------------------------------------------------------------------


def check_qrels_queries(qrels: Qrels, pilot_qids: set[str]) -> None:
    extra = sorted(set(qrels) - pilot_qids)
    if extra:
        raise TuneError(f"pilot qrels contain non-pilot qid(s): {_shown(extra)}")
    absent = sorted(pilot_qids - set(qrels))
    if absent:
        raise TuneError(f"pilot qrels have no labels for pilot qid(s): {_shown(absent)}")


def check_coverage(rankings: Mapping[str, Mapping[Config, Sequence[str]]], qrels: Qrels) -> None:
    """Every doc in every config's top k must carry a final human label. A missing label is an error, never 0."""
    missing = sorted(
        {(qid, doc) for qid, by_cfg in rankings.items() for ids in by_cfg.values() for doc in ids}
        - {(qid, doc) for qid, grades in qrels.items() for doc in grades}
    )
    if missing:
        shown = _shown([f"{q}/{d}" for q, d in missing])
        raise TuneError(f"{len(missing)} retrieved pair(s) have no final relevance label: {shown}")


def score_grid(rankings: Mapping[str, Mapping[Config, Sequence[str]]], qrels: Qrels, k: int = K) -> dict:
    """qid -> config -> nDCG@k (evaluation.metrics.ndcg_at_k, graded 0/1/2 gains)."""
    return {qid: {c: ndcg_at_k(ids, qrels[qid], k) for c, ids in by_cfg.items()} for qid, by_cfg in rankings.items()}


def macro_means(per_query: Mapping[str, Mapping[Config, float]]) -> dict[Config, float]:
    configs = next(iter(per_query.values())).keys()
    return {c: sum(scores[c] for scores in per_query.values()) / len(per_query) for c in configs}


@dataclass(frozen=True)
class Selection:
    status: str  # "default": default is (tied for) best; "unique": one non-default best; "tie": no unique winner
    chosen: Config | None
    best: tuple[Config, ...]
    best_score: float


def select_config(means: Mapping[Config, float], default: Config = DEFAULT, tol: float = TIE_TOL) -> Selection:
    if default not in means:
        raise TuneError(f"default {_fmt(default)} is not in the grid")
    best_score = max(means.values())
    best = tuple(sorted(c for c, v in means.items() if best_score - v <= tol))
    if default in best:
        return Selection("default", default, best, best_score)
    if len(best) == 1:
        return Selection("unique", best[0], best, best_score)
    return Selection("tie", None, best, best_score)


def result_rows(per_query: Mapping[str, Mapping[Config, float]], means: Mapping[Config, float]) -> list[dict]:
    rows = [
        {"qid": qid, "k1": c[0], "b": c[1], "ndcg_at_10": f"{per_query[qid][c]:.6f}"}
        for qid in sorted(per_query)
        for c in CONFIGS
    ]
    rows += [{"qid": "all", "k1": c[0], "b": c[1], "ndcg_at_10": f"{means[c]:.6f}"} for c in CONFIGS]
    return rows


def _num(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


# --- command line -------------------------------------------------------------------------------------------------


@dataclass
class Inputs:
    queries: list[dict[str, str]]
    tokens: dict[str, list[str]]
    index: InvertedIndex
    fingerprint: dict


def load_inputs(queries_dir: Path, corpus_path: Path, index_dir: Path) -> Inputs:
    if not Path(corpus_path).is_file():
        raise TuneError(f"corpus not found: {corpus_path}")
    index_path = Path(index_dir) / f"{TOKENIZER}.json"
    if not index_path.is_file():
        raise TuneError(f"index not found: {index_path} (build it with `python -m indexing.build_index`)")
    queries = pilot_queries(queries_dir)
    tokens = tokenize_queries(queries)
    index = InvertedIndex.load(index_path)
    return Inputs(queries, tokens, index, input_fingerprint(index, index_path, corpus_path, queries, tokens))


def _load_docs(corpus_path: Path) -> dict[str, dict]:
    return {r["doc_id"]: r for r in read_jsonl(corpus_path)}


def cmd_pool(force: bool, seed: int) -> int:
    inputs = load_inputs(QUERIES_DIR, CORPUS_PATH, INDEX_DIR)
    if len(inputs.queries) != EXPECTED_PILOT_QUERIES:
        raise TuneError(f"expected {EXPECTED_PILOT_QUERIES} pilot queries, found {len(inputs.queries)}")
    rankings = rank_grid(inputs.index, inputs.tokens)
    metadata = {
        "inputs": inputs.fingerprint,
        "bm25_config_at_pool_time": dict(load_config()["bm25"]),
        "git": pool.git_state(exclude=pool.generated_pathspecs(PILOT_DIR)),
    }
    loads = build_pilot_pool(_load_docs(CORPUS_PATH), inputs.queries, rankings, PILOT_DIR, seed, force, metadata)
    print(f"{len(inputs.queries)} pilot queries x {len(CONFIGS)} BM25 configurations, top {K}")
    for qid in sorted(rankings):
        print(f"  {qid}: {len({d for ids in rankings[qid].values() for d in ids})} pooled documents")
    for judge, n in loads.items():
        print(f"  {judge}: {n} pairs")
    return 0


def cmd_merge() -> int:
    result = merge(PILOT_DIR, PILOT_QRELS_PATH)
    a = result.agreement
    print(f"{a['pairs']} pairs judged twice")
    for name in ("graded", "binary"):
        print(f"  {name}: exact agreement {_num(a[name]['agreement'])}, Cohen's kappa {_num(a[name]['kappa'])}")
    print(f"  disagreements: {result.disagreements} (see {PILOT_DIR / ADJUDICATION_NAME})")
    if result.pending:
        print(
            f"{len(result.pending)} disagreement(s) still need a human `rel` in {ADJUDICATION_NAME}:", file=sys.stderr
        )
        for qid, doc_id in result.pending:
            print(f"  {qid}\t{doc_id}", file=sys.stderr)
        print(f"{PILOT_QRELS_PATH.name} not written", file=sys.stderr)
        return 1
    print(f"{PILOT_QRELS_PATH}: {result.qrels_status}")
    return 0


def cmd_score(force: bool) -> int:
    if RESULTS_PATH.exists() and not force:
        raise FileExistsError(f"score output exists (rerun with --force): {RESULTS_PATH}")
    _check_pilot_dir(PILOT_DIR)
    _check_pilot_qrels_path(PILOT_QRELS_PATH)
    manifest_path = PILOT_DIR / pool.POOL_MANIFEST_PATH.name
    if not manifest_path.is_file():
        raise TuneError(f"pilot pool manifest not found: {manifest_path}; run `pool` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = load_inputs(QUERIES_DIR, CORPUS_PATH, INDEX_DIR)
    verify_fingerprint(manifest, inputs.fingerprint)

    if not PILOT_QRELS_PATH.is_file():
        raise TuneError(f"{PILOT_QRELS_PATH} not found; run `merge` first")
    qrels = read_qrels(PILOT_QRELS_PATH)
    _, _, merged, pending = resolve_labels(PILOT_DIR)
    if pending or merged != qrels:
        raise TuneError(f"{PILOT_QRELS_PATH.name} does not match the judge sheets and adjudication; rerun `merge`")
    check_qrels_queries(qrels, {q["qid"] for q in inputs.queries})

    rankings = rank_grid(inputs.index, inputs.tokens)
    check_coverage(rankings, qrels)
    per_query = score_grid(rankings, qrels)
    means = macro_means(per_query)
    selection = select_config(means)
    pool._write_tsv(RESULTS_PATH, RESULT_FIELDS, result_rows(per_query, means))

    print(f"mean nDCG@10 over {len(per_query)} pilot queries")
    for c in sorted(CONFIGS, key=lambda c: (-means[c], c)):
        print(f"  {_fmt(c):<16} {means[c]:.4f}{'  (default)' if c == DEFAULT else ''}")
    if selection.status == "tie":
        print("no unique winner: " + "; ".join(_fmt(c) for c in selection.best))
    else:
        print(f"selected: {_fmt(selection.chosen)} ({selection.status})")
    print(f"wrote {RESULTS_PATH}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tune BM25 k1 and b on the pilot queries (#31).")
    sub = parser.add_subparsers(dest="step", required=True)
    p_pool = sub.add_parser("pool", help="write blind pilot judging sheets for all 12 configurations")
    p_pool.add_argument("--seed", type=int, default=pool.SEED)
    p_pool.add_argument("--force", action="store_true", help="overwrite blank sheets, method map and manifest")
    sub.add_parser("merge", help="combine both judges' labels; write adjudication.tsv and pilot_qrels.tsv")
    p_score = sub.add_parser("score", help="nDCG@10 per configuration; write the results TSV")
    p_score.add_argument("--force", action="store_true", help="overwrite the results TSV")
    args = parser.parse_args(argv)
    try:
        if args.step == "pool":
            return cmd_pool(args.force, args.seed)
        if args.step == "merge":
            return cmd_merge()
        return cmd_score(args.force)
    except (TuneError, pool.PoolError, FileExistsError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
