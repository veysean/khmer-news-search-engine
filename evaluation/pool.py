"""Pool the top-k results of every run per test query and write blind judging sheets.

    python -m evaluation.pool            # data/judgments/to_judge/<member>.tsv + pool_methods.tsv + pool_manifest.json
    python -m evaluation.pool --force    # regenerate: overwrites only those generated files

Each query goes to the two non-author judges with the lightest load, so every pair is judged twice.
pool_methods.tsv records which run returned each doc_id; do not open it before judging ends.
pool_manifest.json records what the pool was built from (corpus, index, BM25 parameters, git state).

Only `test` queries are pooled here. Pilot queries are validated but pooled and judged separately for
BM25 tuning (#31). Freeze the BM25 parameters before generating the final test pool (docs/judging_guide.md).
"""

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from common.paths import CORPUS_PATH, INDEX_DIR, JUDGMENTS_DIR, QUERIES_DIR, ROOT
from evaluation.evaluate import RUN_IDS
from preprocessing.config import load_config
from retrieval.search import SearchEngine

SEED = 13
K = 10
JUDGES_PER_QUERY = 2
SNIPPET_CHARS = 300

POOL_METHODS_PATH = JUDGMENTS_DIR / "pool_methods.tsv"
POOL_MANIFEST_PATH = JUDGMENTS_DIR / "pool_manifest.json"
TO_JUDGE_DIRNAME = "to_judge"
SHEET_FIELDS = ["qid", "query", "intent", "doc_id", "title", "snippet", "url", "rel"]
METHOD_FIELDS = ["qid", "run_id", "rank", "doc_id"]

QUERY_FIELDS = ("qid", "query", "set", "intent")
QUERY_SETS = ("test", "pilot")


class PoolError(ValueError):
    """Invalid query files or corpus data; nothing has been written."""


def read_query_rows(queries_dir: Path = QUERIES_DIR) -> list[dict[str, str]]:
    """Every row (test and pilot) of every <member>.tsv, validated, with `set` normalized and the author added.

    Raises PoolError for: no query files, a missing header or required column, a row with too many or too few
    fields, an empty or whitespace-containing qid, empty query or intent, a set other than test/pilot (compared
    after stripping and lowercasing), or a qid used twice (in any file, in any set).
    """
    paths = sorted(queries_dir.glob("*.tsv"))
    if not paths:
        raise PoolError(f"no query files (*.tsv) in {queries_dir}")
    rows: list[dict[str, str]] = []
    seen: dict[str, str] = {}  # qid -> "file:line" where it first appeared
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as f:  # utf-8-sig: accept files saved with a BOM
            reader = csv.DictReader(f, delimiter="\t")
            if reader.fieldnames is None:
                raise PoolError(f"{path.name}: empty file, expected a header with {', '.join(QUERY_FIELDS)}")
            missing = [c for c in QUERY_FIELDS if c not in reader.fieldnames]
            if missing:
                raise PoolError(f"{path.name}: missing required column(s) {', '.join(missing)}")
            for row in reader:
                where = f"{path.name}:{reader.line_num}"
                if None in row or any(v is None for v in row.values()):
                    raise PoolError(f"{where}: expected {len(reader.fieldnames)} tab-separated fields")
                qid = row["qid"]
                if not qid.strip() or qid != "".join(qid.split()):
                    raise PoolError(f"{where}: qid must be non-empty and contain no whitespace, got {qid!r}")
                query_set = row["set"].strip().lower()
                if query_set not in QUERY_SETS:
                    raise PoolError(f"{where}: {qid}: set must be one of {', '.join(QUERY_SETS)}, got {row['set']!r}")
                for field in ("query", "intent"):
                    if not row[field].strip():
                        raise PoolError(f"{where}: {qid}: empty {field}")
                if qid in seen:
                    raise PoolError(f"{where}: duplicate qid {qid} (first seen at {seen[qid]})")
                seen[qid] = where
                rows.append({**row, "set": query_set, "author": path.stem})
    return rows


def read_test_queries(queries_dir: Path = QUERIES_DIR) -> list[dict[str, str]]:
    """Test rows of every <member>.tsv, with the author added. Pilot rows are validated, then left out."""
    return [row for row in read_query_rows(queries_dir) if row["set"] == "test"]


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
            raise PoolError(
                f"{qid}: need {JUDGES_PER_QUERY} judges besides the author, only {len(candidates)} available"
            )
        assignment[qid] = candidates[:JUDGES_PER_QUERY]
        for j in assignment[qid]:
            load[j] += sizes[qid]

    # Each move strictly lowers the sum of squared loads, so this terminates.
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


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def output_paths(judges: list[str], out_dir: Path = JUDGMENTS_DIR) -> list[Path]:
    """Every file build_pool writes: one blank sheet per judge, the method map and the manifest."""
    sheets = [out_dir / TO_JUDGE_DIRNAME / f"{judge}.tsv" for judge in judges]
    return [*sheets, out_dir / POOL_METHODS_PATH.name, out_dir / POOL_MANIFEST_PATH.name]


def _is_human_judgment(path: Path) -> bool:
    """Completed judgments that must never be written by this script, even with --force."""
    name = path.name
    return name == "qrels.tsv" or name.startswith(("judge_", "pilot_"))


def labeled_rows(sheet: Path) -> int | None:
    """Rows of an existing judging sheet whose `rel` is not blank; None if it is not a readable sheet with `rel`."""
    try:
        with open(sheet, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if not reader.fieldnames or "rel" not in reader.fieldnames:
                return None
            return sum(bool((row.get("rel") or "").strip()) for row in reader)
    except (OSError, UnicodeDecodeError, csv.Error):
        return None


def check_outputs(paths: list[Path], out_dir: Path, force: bool) -> None:
    """Refuse to write anything but the generated files, and refuse to overwrite them unless force=True.

    An existing to_judge sheet that holds any relevance label (or is not a readable sheet) is never overwritten,
    even with force=True: completed work belongs in judge_<member>.tsv.
    """
    sheet_dir = out_dir / TO_JUDGE_DIRNAME
    allowed = {out_dir / POOL_METHODS_PATH.name, out_dir / POOL_MANIFEST_PATH.name}
    for path in paths:
        generated_sheet = path.parent == sheet_dir and path.suffix == ".tsv"
        if _is_human_judgment(path) or not (generated_sheet or path in allowed):
            raise PoolError(f"refusing to write {path}: only blank sheets, pool_methods.tsv and the manifest")
    for path in paths:
        if path.parent != sheet_dir or not path.exists():
            continue
        labeled = labeled_rows(path)
        if labeled is None:
            raise PoolError(f"refusing to overwrite {path}: it is not a readable judging sheet with a rel column")
        if labeled:
            raise PoolError(
                f"refusing to overwrite {path}: {labeled} row(s) already have a rel label, even with --force. "
                f"Save completed work as {out_dir / f'judge_{path.stem}.tsv'}, then restore the blank sheet "
                f"(git checkout -- {_rel(path)}) before regenerating."
            )
    existing = [p for p in paths if p.exists()]
    if existing and not force:
        listed = "\n  ".join(str(p) for p in existing)
        raise FileExistsError(f"pool output already exists (rerun with --force to regenerate):\n  {listed}")


def build_pool(
    engine: SearchEngine,
    queries: list[dict[str, str]],
    k: int = K,
    seed: int = SEED,
    out_dir: Path = JUDGMENTS_DIR,
    force: bool = False,
    metadata: dict | None = None,
) -> dict[str, int]:
    """Write the judging sheets, the method map and the manifest. Returns pairs per judge.

    Checks the output files before running any retrieval, and every pooled doc_id against engine.docs before
    writing; on any failure nothing is written.
    """
    if any(q.get("set", "test") != "test" for q in queries):
        raise PoolError("build_pool pools test queries only; pilot queries are pooled separately (#31)")
    judges = sorted({q["author"] for q in queries})
    targets = output_paths(judges, out_dir)
    check_outputs(targets, out_dir, force)

    pools, method_rows = {}, []
    for q in queries:
        results = {}
        for run_id in RUN_IDS:
            method, tokenizer = run_id.split("_", 1)
            results[run_id] = [doc_id for doc_id, _ in engine.rank(q["query"], method, tokenizer, k)]
        pools[q["qid"]], rows = pool_query(results, seed, q["qid"])
        method_rows.extend(rows)

    missing = [f"{qid}/{doc_id}" for qid, pool in pools.items() for doc_id in pool if doc_id not in engine.docs]
    if missing:
        shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        raise PoolError(f"{len(missing)} pooled document(s) missing from the corpus: {shown}")

    authors = {q["qid"]: q["author"] for q in queries}
    assignment = assign_judges({qid: len(p) for qid, p in pools.items()}, authors, judges, seed)

    sheets: dict[str, list[dict]] = {j: [] for j in judges}
    for q in queries:
        for doc_id in pools[q["qid"]]:
            doc = engine.docs[doc_id]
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

    loads = {j: len(rows) for j, rows in sheets.items()}
    manifest = {
        **(metadata or {}),
        "generator": "evaluation.pool",
        "params": {
            "k": k,
            "seed": seed,
            "judges_per_query": JUDGES_PER_QUERY,
            "snippet_chars": SNIPPET_CHARS,
            "run_ids": list(RUN_IDS),
        },
        "pool": {
            "test_queries": len(queries),
            "pairs": sum(len(p) for p in pools.values()),
            "pairs_per_judge": loads,
            "queries_per_judge": {j: sum(j in chosen for chosen in assignment.values()) for j in judges},
        },
    }

    for judge, rows in sheets.items():
        _write_tsv(out_dir / TO_JUDGE_DIRNAME / f"{judge}.tsv", SHEET_FIELDS, rows)
    _write_tsv(out_dir / POOL_METHODS_PATH.name, METHOD_FIELDS, method_rows)
    _write_json(out_dir / POOL_MANIFEST_PATH.name, manifest)
    return loads


def _sha256(path: Path) -> str:
    """SHA-256 of the file with CRLF read as LF, so a Windows checkout (core.autocrlf) hashes like macOS/Linux."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _rel(path: Path) -> str:
    """Path relative to the repository root (forward slashes) when possible."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def generated_pathspecs(out_dir: Path = JUDGMENTS_DIR, root: Path = ROOT) -> list[str]:
    """The files this script writes, as repository-relative paths, so git_state can leave them out."""
    paths = [out_dir / TO_JUDGE_DIRNAME, out_dir / POOL_METHODS_PATH.name, out_dir / POOL_MANIFEST_PATH.name]
    specs = []
    for path in paths:
        try:
            specs.append(path.resolve().relative_to(root.resolve()).as_posix())
        except ValueError:
            continue
    return specs


def git_state(root: Path = ROOT, exclude: list[str] | None = None) -> dict:
    """Commit SHA, whether the source tree differs from it, a SHA-256 of that diff, and untracked files.

    The pool's own outputs (`exclude`, default generated_pathspecs()) are left out of all three, so regenerating
    the pool from a clean commit records dirty=False and the manifest never describes itself. Commit the code,
    regenerate, then commit the outputs separately: the recorded commit is the code that built the pool.
    All values except `excluded` are None without git.
    """
    exclude = generated_pathspecs() if exclude is None else list(exclude)
    spec = ["--", ".", *(f":(exclude){p}" for p in exclude)]

    def git(*args: str) -> bytes:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").decode().strip()
        status = git("status", "--porcelain", "--untracked-files=all", *spec).decode("utf-8", "replace")
        diff = git("diff", "HEAD", "--binary", "--no-ext-diff", "--no-textconv", *spec)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "diff_sha256": None, "untracked": None, "excluded": exclude}
    lines = status.splitlines()
    return {
        "commit": commit,
        "dirty": bool(lines),
        "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None,
        "untracked": sorted(line[3:] for line in lines if line.startswith("??")),
        "excluded": exclude,
    }


def require_inputs(corpus_path: Path, index_dir: Path) -> None:
    """Fail with a clear message when the corpus or an index the runs need is missing."""
    if not corpus_path.is_file():
        raise PoolError(f"corpus not found: {corpus_path}")
    for tokenizer in sorted({run_id.split("_", 1)[1] for run_id in RUN_IDS}):
        index_path = index_dir / f"{tokenizer}.json"
        if not index_path.is_file():
            raise PoolError(f"index not found: {index_path} (build it with `python -m indexing.build_index`)")


def pool_metadata(engine: SearchEngine, corpus_path: Path = CORPUS_PATH, queries_dir: Path = QUERIES_DIR) -> dict:
    """What the pool was built from: corpus, indexes, BM25 parameters, query files and git state."""
    rows = read_query_rows(queries_dir)
    indexes = {}
    for tokenizer in sorted({run_id.split("_", 1)[1] for run_id in RUN_IDS}):
        index_path = engine.index_dir / f"{tokenizer}.json"
        index = engine.index(tokenizer)
        indexes[tokenizer] = {
            "path": _rel(index_path),
            "sha256": _sha256(index_path),
            "num_docs": index.num_docs,
            "vocabulary_size": len(index.vocabulary()),
            "avgdl": round(index.avgdl, 6),
        }
    return {
        "bm25": dict(load_config()["bm25"]),
        "corpus": {"path": _rel(corpus_path), "sha256": _sha256(corpus_path), "num_docs": len(engine.docs)},
        "indexes": indexes,
        "queries": {
            "files": {_rel(p): _sha256(p) for p in sorted(queries_dir.glob("*.tsv"))},
            "test": sum(r["set"] == "test" for r in rows),
            "pilot_excluded": sum(r["set"] == "pilot" for r in rows),
        },
        "git": git_state(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pool test-query results into blind judging sheets.")
    parser.add_argument("--k", type=int, default=K, help="results per run to pool")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing blank sheets, pool_methods.tsv and pool_manifest.json (never completed judgments)",
    )
    args = parser.parse_args(argv)

    try:
        queries = read_test_queries(QUERIES_DIR)
        if not queries:
            raise PoolError(f"no test queries in {QUERIES_DIR}")
        check_outputs(output_paths(sorted({q["author"] for q in queries}), JUDGMENTS_DIR), JUDGMENTS_DIR, args.force)
        require_inputs(CORPUS_PATH, INDEX_DIR)
        engine = SearchEngine(CORPUS_PATH, INDEX_DIR)
        metadata = pool_metadata(engine, CORPUS_PATH, QUERIES_DIR)
        loads = build_pool(engine, queries, args.k, args.seed, JUDGMENTS_DIR, force=args.force, metadata=metadata)
    except (PoolError, FileExistsError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{len(queries)} test queries, runs: {', '.join(RUN_IDS)}")
    for judge, n in loads.items():
        print(f"  {judge}: {n} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
