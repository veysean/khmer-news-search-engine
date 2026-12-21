
"""Compare TF-IDF and BM25 rankings on the test queries (#32).

    python -m evaluation.compare_rankings
    python -m evaluation.compare_rankings --k 10 --examples 5
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from common.paths import QRELS_PATH, RUNS_DIR
from evaluation.evaluate import load_test_queries, run_path
from evaluation.files import Qrels, Run, read_qrels, read_run

TFIDF_RUN_ID = "tfidf_khmernltk"
BM25_RUN_ID = "bm25_khmernltk"

K = 10
EXAMPLES = 5


class ComparisonError(ValueError):
    """Invalid or inconsistent ranking comparison inputs."""


def top_k_docs(run: Run, qid: str, k: int = K) -> list[str]:
    """Return the top-k document IDs for a query."""
    return [doc_id for doc_id, _ in run.get(qid, [])[:k]]


def jaccard_overlap(
    tfidf_docs: Sequence[str],
    bm25_docs: Sequence[str],
) -> float:
    """Calculate Jaccard similarity between two document rankings."""
    tfidf_set = set(tfidf_docs)
    bm25_set = set(bm25_docs)
    union = tfidf_set | bm25_set

    if not union:
        return 0.0

    return len(tfidf_set & bm25_set) / len(union)


def compare_queries(
    tfidf_run: Run,
    bm25_run: Run,
    qids: Sequence[str],
    k: int = K,
) -> dict[str, dict]:
    """Calculate top-k overlap and shared/unique documents per query."""
    results = {}

    for qid in qids:
        tfidf_docs = top_k_docs(tfidf_run, qid, k)
        bm25_docs = top_k_docs(bm25_run, qid, k)

        tfidf_set = set(tfidf_docs)
        bm25_set = set(bm25_docs)

        results[qid] = {
            "overlap": jaccard_overlap(tfidf_docs, bm25_docs),
            "shared": sorted(tfidf_set & bm25_set),
            "tfidf_only": [d for d in tfidf_docs if d not in bm25_set],
            "bm25_only": [d for d in bm25_docs if d not in tfidf_set],
            "tfidf_docs": tfidf_docs,
            "bm25_docs": bm25_docs,
        }

    return results


def select_examples(
    results: Mapping[str, Mapping],
    count: int = EXAMPLES,
) -> list[str]:
    """Select queries spread across the overlap range."""
    if not results:
        return []

    ranked = sorted(results, key=lambda qid: (results[qid]["overlap"], qid))

    count = min(count, len(ranked))

    if count == 1:
        return [ranked[len(ranked) // 2]]

    indices = [
        round(i * (len(ranked) - 1) / (count - 1))
        for i in range(count)
    ]

    return [ranked[i] for i in indices]


def validate_inputs(
    queries: Mapping[str, str],
    qrels: Qrels,
    tfidf_run: Run,
    bm25_run: Run,
    k: int,
) -> None:
    """Validate query coverage and relevance labels."""
    qids = set(queries)

    if not qids:
        raise ComparisonError("No test queries found.")

    if set(qrels) != qids:
        raise ComparisonError(
            "Qrels and test queries do not contain the same query IDs."
        )

    for run_id, run in (
        (TFIDF_RUN_ID, tfidf_run),
        (BM25_RUN_ID, bm25_run),
    ):
        unknown = sorted(set(run) - qids)

        if unknown:
            raise ComparisonError(
                f"{run_id} contains unknown query IDs: {unknown[:5]}"
            )

        missing = sorted(
            {
                f"{qid}/{doc_id}"
                for qid in qids
                for doc_id in top_k_docs(run, qid, k)
                if doc_id not in qrels[qid]
            }
        )

        if missing:
            raise ComparisonError(
                f"{run_id} has {len(missing)} retrieved document(s) "
                f"without relevance labels: {missing[:5]}"
            )


def print_summary(results: Mapping[str, Mapping], k: int) -> None:
    """Print per-query and macro-average top-k overlap."""
    print("\n" + "=" * 65)
    print("TF-IDF vs BM25: TOP-K RANKING OVERLAP")
    print("=" * 65)

    print(f"\n{'Query':<15}{'Shared':>10}{'Overlap':>12}")
    print("-" * 37)

    for qid, result in sorted(results.items()):
        shared = len(result["shared"])
        overlap = result["overlap"]

        print(f"{qid:<15}{shared:>10}{overlap:>11.4f}")

    mean_overlap = sum(r["overlap"] for r in results.values()) / len(results)

    print("-" * 37)
    print(f"Queries: {len(results)}")
    print(f"Top K: {k}")
    print(f"Mean Jaccard overlap: {mean_overlap:.4f}")


def print_examples(
    examples: Sequence[str],
    results: Mapping[str, Mapping],
    queries: Mapping[str, str],
    tfidf_run: Run,
    bm25_run: Run,
    qrels: Qrels,
) -> None:
    """Print selected rankings side by side with relevance labels."""
    for qid in examples:
        result = results[qid]

        print("\n" + "=" * 85)
        print(f"QUERY: {qid}")
        print(f"Text: {queries[qid]}")
        print(f"Top-10 Jaccard overlap: {result['overlap']:.4f}")
        print("=" * 85)

        print(f"\n{'TF-IDF RANKING':<42}BM25 RANKING")
        print("-" * 85)

        tfidf_docs = result["tfidf_docs"]
        bm25_docs = result["bm25_docs"]

        max_rank = max(len(tfidf_docs), len(bm25_docs))

        for i in range(max_rank):
            left = ""
            right = ""

            if i < len(tfidf_docs):
                doc_id = tfidf_docs[i]
                score = tfidf_run[qid][i][1]
                rel = qrels[qid][doc_id]
                left = f"{i + 1}. {doc_id} (rel={rel}, score={score:.4f})"

            if i < len(bm25_docs):
                doc_id = bm25_docs[i]
                score = bm25_run[qid][i][1]
                rel = qrels[qid][doc_id]
                right = f"{i + 1}. {doc_id} (rel={rel}, score={score:.4f})"

            print(f"{left:<42}{right}")

        print("\nShared documents:", len(result["shared"]))
        print("TF-IDF only:", len(result["tfidf_only"]))
        print("BM25 only:", len(result["bm25_only"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare TF-IDF and BM25 rankings on test queries."
    )
    parser.add_argument("--k", type=int, default=K, help="Ranking cutoff.")
    parser.add_argument(
        "--examples",
        type=int,
        default=EXAMPLES,
        help="Number of representative queries to display.",
    )

    args = parser.parse_args(argv)

    if args.k < 1 or args.examples < 1:
        parser.error("--k and --examples must be positive.")

    try:
        queries = load_test_queries()
        qrels = read_qrels(QRELS_PATH)

        tfidf_path = run_path(TFIDF_RUN_ID, RUNS_DIR)
        bm25_path = run_path(BM25_RUN_ID, RUNS_DIR)

        for path in (tfidf_path, bm25_path):
            if not path.is_file():
                raise FileNotFoundError(f"Run file not found: {path}")

        tfidf_run = read_run(tfidf_path)
        bm25_run = read_run(bm25_path)

        validate_inputs(
            queries,
            qrels,
            tfidf_run,
            bm25_run,
            args.k,
        )

        results = compare_queries(
            tfidf_run,
            bm25_run,
            sorted(queries),
            args.k,
        )

        print_summary(results, args.k)

        examples = select_examples(results, args.examples)

        print_examples(
            examples,
            results,
            queries,
            tfidf_run,
            bm25_run,
            qrels,
        )

        return 0

    except (ComparisonError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
