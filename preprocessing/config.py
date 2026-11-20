"""Load config/preprocessing_config.json. Every preprocessing setting lives in that file."""

import json
from functools import cache
from pathlib import Path

from common.paths import CONFIG_DIR, ROOT

CONFIG_PATH = CONFIG_DIR / "preprocessing_config.json"


@cache
def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@cache
def load_stopwords(path: str | Path | None = None) -> frozenset[str]:
    """One word per line; blank lines and lines starting with # are ignored."""
    path = Path(path) if path else ROOT / load_config()["stopwords_file"]
    words = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return frozenset(w for w in words if w and not w.startswith("#"))
