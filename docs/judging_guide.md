# Relevance judging guide

How to fill in your judging sheet (issues #25–#28), and what every evaluation file contains.

## Contents

- [Why we judge](#why-we-judge)
- [The workflow](#the-workflow)
- [What to do with your sheet](#what-to-do-with-your-sheet)
- [How to choose 0, 1 or 2](#how-to-choose-0-1-or-2)
- [Rules](#rules)
- [Editing the file safely](#editing-the-file-safely)
- [The files and their columns](#the-files-and-their-columns)

## Why we judge

To score a search method (nDCG@10, P@10, MRR@10) we need to know which articles are relevant to each query.
Judging 40 queries against all 3,726 articles is impossible, so we judge only the **pool**: the top 10 results
of every method for every test query, with duplicates removed. That gives 698 query–article pairs.

Every pair is judged by **two** members independently. Nobody judges their own queries.

## The workflow

```
data/queries/<member>.tsv          40 test queries written by the team (#20–#23)
        │
        ▼  python -m evaluation.pool  (#24)
data/judgments/to_judge/<member>.tsv   blank sheet, one per member     ← you start here
data/judgments/pool_methods.tsv        hidden: which method found what
        │
        ▼  each member fills the rel column (#25–#28)
data/judgments/<member>.tsv            your finished sheet             ← you deliver this
        │
        ▼  compare the two labels per pair, settle disagreements (#29)
data/judgments/qrels.tsv               one final label per pair
        │
        ▼  python -m evaluation.evaluate run / score  (#30)
data/runs/<run_id>.tsv, results/       the scores we report
```

## What to do with your sheet

1. Copy `data/judgments/to_judge/<you>.tsv` to `data/judgments/<you>.tsv`. Edit only the copy.
2. For every row, read the `intent`, then the `title` and `snippet`. Open the `url` when that is not enough.
3. Type `0`, `1` or `2` in the `rel` column.
4. Change nothing else: no deleted, added or reordered rows, no edits to other columns.
5. Open a PR that contains only `data/judgments/<you>.tsv` (see your issue for the branch name).

Each sheet has about 350 rows across about 20 queries. Rows for the same query are grouped together, so you can
keep one intent in mind while you judge its articles.

## How to choose 0, 1 or 2

Judge against the **intent** (what the query writer was looking for), not just whether the query words appear.

| Label | Meaning | Ask yourself |
|---|---|---|
| **2** | Highly relevant | Is the article mainly about what the intent describes? Would the searcher be happy to find it? |
| **1** | Partially relevant | Is it on the right topic but about a different aspect or event, or does it cover the intent only in part of the article? |
| **0** | Not relevant | Is it about something else, even if it shares some words with the query? |

Example: query `so-08` ក្លឹបភ្នំពេញក្រោន, intent *"Articles about Phnom Penh Crown football club: its matches,
results, players or league standing"*.

- **2**: a match report of a Phnom Penh Crown game, or news about a Phnom Penh Crown player transfer.
- **1**: a league round-up where Phnom Penh Crown is one of several clubs mentioned.
- **0**: an article about a different club, or about something in Phnom Penh that has nothing to do with football.

Tricky cases:

- **Same story from two sites.** Judge each article on its own; both can be 2.
- **Only a passing mention** of the topic: usually 1, or 0 if the mention is incidental.
- **Old article** that matches the intent: still relevant. The date does not matter unless the intent names one.
- **Broken URL or empty snippet.** Judge from the title. If you really cannot tell, use 0 and add a note in your PR.
- **Unsure between two labels.** Pick the lower one. Disagreements are discussed in #29 anyway.

## Rules

- **Do not open `pool_methods.tsv`** until everyone has finished. Knowing which method found an article biases you.
- **Do not discuss labels with your co-judge** until you have both submitted.
- **Label every row.** A sheet is done when every `rel` cell holds 0, 1 or 2.

## Editing the file safely

The files are UTF-8 and tab-separated (TSV), with Khmer text in several columns.

- **Google Sheets (recommended):** *File → Import → Upload*, separator type *Tab*. Fill in `rel`, then
  *File → Download → Tab-separated values (.tsv)* and save it as `data/judgments/<you>.tsv`.
- **VS Code:** edit the file directly; type the label after the last tab on each line.
- **Avoid Excel on macOS:** it often saves in a different encoding or with commas instead of tabs, which breaks the
  Khmer text.

Before you open your PR, check that the file still has the same number of lines as the blank sheet, and that the
header is `qid  query  intent  doc_id  title  snippet  url  rel`.

## The files and their columns

All files are UTF-8, tab-separated, with a header row.

### Query files: `data/queries/<member>.tsv`

The queries each member wrote. Pooling uses only the `test` rows.

| Column | Meaning | Example |
|---|---|---|
| `qid` | Query id: author prefix (`so`, `ve`, `ge`, `si`) and a number | `so-08` |
| `query` | What a user would type into the search box | `ក្លឹបភ្នំពេញក្រោន` |
| `set` | `test` (scored in the final results) or `pilot` (only for tuning, never judged) | `test` |
| `category` | News category the query is about | `sport` |
| `intent` | What the searcher wants, in plain English. This is the rule for judging. | `Articles about Phnom Penh Crown football club: ...` |

### Blank judging sheets: `data/judgments/to_judge/<member>.tsv`

Written by `evaluation/pool.py`. One row per query–article pair you must judge.

| Column | Meaning | Example |
|---|---|---|
| `qid` | Which query this row belongs to | `ge-01` |
| `query` | The query text, repeated on each row for convenience | `រដ្ឋសភា` |
| `intent` | What the searcher wants: judge against this | `Articles about Cambodia's National Assembly, ...` |
| `doc_id` | Id of the article (site prefix + article number) | `dap_352759` |
| `title` | The article's headline | `រដ្ឋសភា បោះឆ្នោតគាំទ្រ...` |
| `snippet` | The first 300 characters of the cleaned article text | `ភ្នំពេញ ៖ ក្នុងសម័យប្រជុំ...` |
| `url` | Link to the full article on the news site | `https://dap-news.com/...` |
| `rel` | **Empty. This is the only column you fill in:** 0, 1 or 2 | |

The rows of each query are shuffled, so the order says nothing about which method found the article or how high it
ranked.

### Your finished sheet: `data/judgments/<member>.tsv`

The same columns as the blank sheet, with `rel` filled in on every row. This is what you commit in #25–#28.

### Method map: `data/judgments/pool_methods.tsv` (do not open while judging)

Which method returned which article, at which rank. Used after judging to compare methods (#32).

| Column | Meaning | Example |
|---|---|---|
| `qid` | Query id | `ge-01` |
| `run_id` | Method and tokenizer: `<method>_<tokenizer>` | `bm25_khmernltk` |
| `rank` | Position in that method's top 10 (1 = first) | `1` |
| `doc_id` | The article the method returned | `dap_352775` |

An article found by several methods appears once per method here, but only once per query in the judging sheets.

### Disagreements: `data/judgments/disagreements.tsv` (#29)

Pairs where the two judges gave different labels, for the team to settle together. The exact columns are decided in #29.

### Final labels: `data/judgments/qrels.tsv` (#29)

One agreed label per pair. This is the ground truth that every metric uses.

| Column | Meaning | Example |
|---|---|---|
| `qid` | Query id | `so-01` |
| `doc_id` | Article id | `ks_2316472` |
| `rel` | Final label: 0, 1 or 2 | `2` |

### Runs: `data/runs/<run_id>.tsv` (#30)

The full ranked output of one method on all test queries, scored against `qrels.tsv`.

| Column | Meaning | Example |
|---|---|---|
| `qid` | Query id | `so-01` |
| `doc_id` | Article id | `ks_2316472` |
| `rank` | Position in the ranking (1 = first) | `1` |
| `score` | The method's score; higher ranks first (Boolean results all score 1.0) | `12.483100` |
