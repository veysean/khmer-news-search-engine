"""Statistics and plots of the tokenized corpus (khmer-nltk), before and after stop-word removal.

python -m preprocessing.token_stats   # -> docs/data_log/tokenization_eda.md, docs/figures/tokenization/*.png
"""

import argparse
import logging
import os
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from common.constants import SOURCE_SITES
from common.jsonl import read_jsonl
from common.paths import ROOT
from preprocessing.tokenize_corpus import TOKENS_NOSTOP_PATH, TOKENS_PATH

REPORT_PATH = ROOT / "docs" / "data_log" / "tokenization_eda.md"
FIGURES_DIR = ROOT / "docs" / "figures" / "tokenization"
TOP_N = 25

STAGES = ("tokens", "nostop")  # the two saved files
STAGE_LABELS = {"tokens": "Tokenized", "nostop": "Stop words removed"}


def stage_stats(records: Iterable[dict], top_n: int = TOP_N) -> dict:
    """Token counts, vocabulary, lengths and top terms of the "tokens" lists."""
    tf: Counter = Counter()
    df: Counter = Counter()
    lengths: list[int] = []
    lengths_by_source: dict[str, list[int]] = defaultdict(list)
    for record in records:
        tokens = record["tokens"]
        tf.update(tokens)
        df.update(set(tokens))
        lengths.append(len(tokens))
        lengths_by_source[record["source_site"]].append(len(tokens))
    num_docs = len(lengths)
    return {
        "docs": num_docs,
        "total_tokens": sum(lengths),
        "vocabulary": len(tf),
        "hapax": sum(1 for count in tf.values() if count == 1),
        "empty_docs": sum(1 for n in lengths if n == 0),
        "mean_length": statistics.fmean(lengths) if lengths else 0.0,
        "median_length": statistics.median(lengths) if lengths else 0,
        "lengths_by_source": dict(lengths_by_source),
        "top_terms": [(term, count, df[term] / num_docs) for term, count in tf.most_common(top_n)],
        "tf": tf,
    }


def removed_terms(before: Counter, after: Counter, top_n: int = TOP_N) -> list[tuple[str, int]]:
    """Terms that disappeared between `before` and `after`, most frequent first."""
    removed = Counter({term: count for term, count in before.items() if term not in after})
    return removed.most_common(top_n)


def corpus_stats(tokens_path: Path = TOKENS_PATH, nostop_path: Path = TOKENS_NOSTOP_PATH) -> dict:
    """{"tokens": stage_stats, "nostop": stage_stats, "removed_stopwords": [(term, count)]}."""
    stats = {
        "tokens": stage_stats(read_jsonl(tokens_path)),
        "nostop": stage_stats(read_jsonl(nostop_path)),
    }
    stats["removed_stopwords"] = removed_terms(stats["tokens"]["tf"], stats["nostop"]["tf"])
    return stats


SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
STAGE_COLORS = {"tokens": "#2a78d6", "nostop": "#eb6834"}
# Latin font first; Khmer glyphs fall back to an installed Khmer font.
FONT_FAMILY = ["Helvetica Neue", "Arial", "DejaVu Sans", "Noto Sans Khmer", "Khmer Sangam MN", "Khmer OS"]


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # Khmer fonts have no bold weight
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": 10,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "legend.frameon": False,
            "legend.labelcolor": INK_SECONDARY,
        }
    )
    return plt


def _compact(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return f"{n:,.0f}"


def _format_axis(axis, compact: bool = False) -> None:
    from matplotlib.ticker import FuncFormatter

    axis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v) if compact else f"{v:,.0f}"))


def _save(fig, path: Path, title: str, subtitle: str) -> Path:
    import matplotlib.pyplot as plt

    height = fig.get_figheight()
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 0.85 / height)
    fig.text(0.01, 1 - 0.22 / height, title, ha="left", va="center", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.47 / height, subtitle, ha="left", va="center", fontsize=9.5, color=INK_SECONDARY)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_stopword_effect(stats: dict, path: Path) -> Path:
    """Total tokens and vocabulary before and after stop-word removal."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    panels = (("total_tokens", "Total tokens"), ("vocabulary", "Vocabulary (distinct terms)"))
    for ax, (key, label) in zip(axes, panels, strict=True):
        values = [stats[stage][key] for stage in STAGES]
        bars = ax.bar(range(len(STAGES)), values, 0.45, color=[STAGE_COLORS[s] for s in STAGES])
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3, fontsize=8.5, color=INK_SECONDARY)
        ax.set_xticks(range(len(STAGES)), [STAGE_LABELS[s] for s in STAGES])
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
        _format_axis(ax.yaxis, compact=True)
        ax.margins(y=0.12)
    before, after = stats["tokens"]["total_tokens"], stats["nostop"]["total_tokens"]
    share = 1 - after / before if before else 0
    return _save(fig, path, "Effect of stop-word removal", f"{before - after:,} tokens removed ({share:.0%})")


def plot_doc_lengths(stats: dict, path: Path) -> Path:
    """Tokens per article after stop-word removal, by source."""
    plt = _pyplot()
    lengths = stats["nostop"]["lengths_by_source"]
    sources = [s for s in SOURCE_SITES if s in lengths] + sorted(set(lengths) - set(SOURCE_SITES))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.boxplot(
        [lengths[s] for s in sources],
        tick_labels=sources,
        widths=0.4,
        patch_artist=True,
        boxprops={"facecolor": STAGE_COLORS["nostop"], "edgecolor": SURFACE},
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": INK_MUTED},
        capprops={"color": INK_MUTED},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": INK_MUTED, "markeredgecolor": "none"},
    )
    for x, source in enumerate(sources, start=1):
        median = statistics.median(lengths[source])
        ax.annotate(f"{median:,.0f}", (x + 0.24, median), va="center", fontsize=8.5, color=INK_SECONDARY)
    ax.set_ylabel("Tokens per article")
    ax.grid(axis="x", visible=False)
    _format_axis(ax.yaxis)
    return _save(
        fig,
        path,
        "Article length after cleaning, by source",
        "Tokens per article after stop-word removal; labels give the median",
    )


def _top_bars(ax, items: list[tuple], color: str) -> None:
    terms = [item[0] for item in items][::-1]
    counts = [item[1] for item in items][::-1]
    bars = ax.barh(range(len(terms)), counts, height=0.62, color=color)
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=3, fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(range(len(terms)), terms, fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    _format_axis(ax.xaxis)


def plot_top_terms(stats: dict, path: Path, top_n: int = TOP_N) -> Path:
    """The most frequent terms before and after stop-word removal, side by side."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.28 * top_n + 1.8))
    for ax, stage in zip(axes, STAGES, strict=True):
        _top_bars(ax, stats[stage]["top_terms"][:top_n], STAGE_COLORS[stage])
        ax.set_title(STAGE_LABELS[stage])
        ax.set_xlabel("Occurrences in the corpus")
    return _save(fig, path, f"Top {top_n} terms", "Before stop-word removal the list is mostly function words")


def plot_removed_stopwords(stats: dict, path: Path, top_n: int = TOP_N) -> Path:
    """The stop words that removed the most tokens."""
    plt = _pyplot()
    items = stats["removed_stopwords"][:top_n]
    fig, ax = plt.subplots(figsize=(7, 0.28 * max(len(items), 1) + 1.8))
    _top_bars(ax, items, STAGE_COLORS["tokens"])
    ax.set_xlabel("Tokens removed")
    removed = stats["tokens"]["total_tokens"] - stats["nostop"]["total_tokens"]
    return _save(fig, path, f"Top {len(items)} stop words removed", f"{removed:,} tokens removed in total")


def plot_zipf(stats: dict, path: Path) -> Path:
    """Rank-frequency (log-log) before and after stop-word removal."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for stage in STAGES:
        counts = sorted(stats[stage]["tf"].values(), reverse=True)
        ax.plot(
            range(1, len(counts) + 1),
            counts,
            color=STAGE_COLORS[stage],
            linewidth=2,
            solid_capstyle="round",
            label=f"{STAGE_LABELS[stage]} ({len(counts):,} terms)",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    _format_axis(ax.xaxis)
    _format_axis(ax.yaxis)
    ax.set_xlabel("Rank of term (log scale)")
    ax.set_ylabel("Occurrences (log scale)")
    ax.legend(loc="upper right")
    return _save(fig, path, "Term frequency by rank (Zipf)", "Stop-word removal flattens the head of the distribution")


PLOTS = {
    "01_stopword_effect.png": plot_stopword_effect,
    "02_doc_length_by_source.png": plot_doc_lengths,
    "03_top_terms.png": plot_top_terms,
    "04_stopwords_removed.png": plot_removed_stopwords,
    "05_zipf.png": plot_zipf,
}


def plot_all(stats: dict, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    return [plot(stats, figures_dir / name) for name, plot in PLOTS.items()]


def _pct(part: float, whole: float) -> str:
    return f"{part / whole:.1%}" if whole else "–"


def render_markdown_report(stats: dict, figures: list[Path], report_path: Path = REPORT_PATH) -> str:
    """The Markdown report; figure links are relative to report_path."""
    before, after = stats["tokens"], stats["nostop"]
    removed = before["total_tokens"] - after["total_tokens"]
    lines = [
        "# Tokenized Corpus EDA",
        "",
        "> Generated by `python -m preprocessing.token_stats`; re-run it instead of editing.",
        "",
        "Input: `data/processed/corpus_v1_tokens.jsonl` (khmer-nltk tokens, punctuation removed) and"
        " `data/processed/corpus_v1_tokens_nostop.jsonl` (the same tokens without stop words), written by"
        " `python -m preprocessing.tokenize_corpus`.",
        "",
        "## 1. Summary",
        "",
        f"- **Articles:** {after['docs']:,} ({after['empty_docs']} empty after cleaning).",
        f"- **Tokens:** {before['total_tokens']:,} -> {after['total_tokens']:,} without stop words"
        f" ({removed:,}, {_pct(removed, before['total_tokens'])} removed).",
        f"- **Vocabulary:** {before['vocabulary']:,} -> {after['vocabulary']:,} distinct terms.",
        f"- **Median article length:** {before['median_length']:,.0f} -> {after['median_length']:,.0f} tokens.",
        "",
        "## 2. Before and after stop-word removal",
        "",
        "| File | Tokens | Vocabulary | Terms seen once | Mean tokens / article | Median |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage in STAGES:
        s = stats[stage]
        lines.append(
            f"| {STAGE_LABELS[stage]} | {s['total_tokens']:,} | {s['vocabulary']:,} |"
            f" {s['hapax']:,} ({_pct(s['hapax'], s['vocabulary'])}) | {s['mean_length']:,.1f} |"
            f" {s['median_length']:,.0f} |"
        )
    lines += [
        "",
        "## 3. Article length after stop-word removal, by source",
        "",
        "| Source | Articles | Median tokens | Mean tokens | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for source, lengths in after["lengths_by_source"].items():
        lines.append(
            f"| `{source}` | {len(lengths):,} | {statistics.median(lengths):,.0f} | {statistics.fmean(lengths):,.1f} |"
            f" {min(lengths):,} | {max(lengths):,} |"
        )
    lines += [
        "",
        f"## 4. Top {TOP_N} terms after stop-word removal",
        "",
        "| Rank | Term | Count | Doc. freq. |",
        "|---:|---|---:|---:|",
    ]
    lines += [f"| {i} | {term} | {count:,} | {df:.0%} |" for i, (term, count, df) in enumerate(after["top_terms"], 1)]
    lines += ["", f"## 5. Most frequent stop words removed (top {TOP_N})", ""]
    lines.append(", ".join(f"{term} ({count:,})" for term, count in stats["removed_stopwords"]) or "None.")
    lines += ["", "## 6. Figures", ""]
    for figure in figures:
        rel = Path(os.path.relpath(Path(figure).resolve(), Path(report_path).resolve().parent))
        lines += [f"![{Path(figure).stem}]({rel.as_posix()})", ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Statistics and plots of the tokenized corpus.")
    parser.add_argument("--tokens", type=Path, default=TOKENS_PATH)
    parser.add_argument("--nostop", type=Path, default=TOKENS_NOSTOP_PATH)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)

    stats = corpus_stats(args.tokens, args.nostop)
    figures = plot_all(stats, args.figures)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown_report(stats, figures, args.out), encoding="utf-8")
    print(f"report -> {args.out}")
    for figure in figures:
        print(f"figure -> {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
