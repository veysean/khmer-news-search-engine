"""Run every method on the queries and score the runs against qrels.

    python -m evaluation.evaluate run      # write data/runs/<method>_<tokenizer>.tsv for all queries
    python -m evaluation.evaluate score    # metrics table + Wilcoxon tests -> stdout / docs

Run ids are "<method>_<tokenizer>", e.g. bm25_khmernltk. Ranked runs report P@10, R@10, F1@10,
MAP, nDCG@10, MRR@10; Boolean runs report set P/R/F1. Compare methods per query with the
Wilcoxon signed-rank test (scipy.stats.wilcoxon) on AP or nDCG@10.
Pilot queries (P01-P10) are for tuning only and are never reported with the test queries.
"""

import argparse
import sys

from preprocessing.tokenization import TOKENIZER_NAMES
from retrieval.search import METHODS

RUN_IDS = [f"{m}_{t}" for m in METHODS for t in TOKENIZER_NAMES]


def make_runs() -> None:
    raise NotImplementedError("TODO: SearchEngine.rank for every query and RUN_ID -> evaluation.files.write_run")


def score_runs() -> None:
    raise NotImplementedError("TODO: per-query metrics, mean table, Wilcoxon between run pairs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval runs.")
    parser.add_argument("step", choices=["run", "score"])
    args = parser.parse_args(argv)
    if args.step == "run":
        make_runs()
    else:
        score_runs()
    return 0


if __name__ == "__main__":
    sys.exit(main())
