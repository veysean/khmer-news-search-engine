"""Repository paths. Always build paths from here; never hard-code absolute paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
RAW_TEST_DIR = RAW_DIR / "test"
HTML_CACHE_DIR = RAW_DIR / "html"  # gitignored
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"  # gitignored, rebuilt from the corpus
QUERIES_DIR = DATA_DIR / "queries"
JUDGMENTS_DIR = DATA_DIR / "judgments"
RUNS_DIR = DATA_DIR / "runs"

CORPUS_PATH = PROCESSED_DIR / "corpus_v1.jsonl"
QUERIES_PATH = QUERIES_DIR / "queries.tsv"
PILOT_QUERIES_PATH = QUERIES_DIR / "pilot_queries.tsv"
QRELS_PATH = JUDGMENTS_DIR / "qrels.tsv"


def raw_path(site: str) -> Path:
    """Full crawl output for one site, e.g. data/raw/raw_cen.jsonl."""
    return RAW_DIR / f"raw_{site}.jsonl"


def raw_test_path(site: str) -> Path:
    """10-article test crawl output for one site, e.g. data/raw/test/test_cen.jsonl."""
    return RAW_TEST_DIR / f"test_{site}.jsonl"
