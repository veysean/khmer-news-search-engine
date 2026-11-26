# Khmer News Search Engine

A search engine over a crawled corpus of Khmer online news, built to compare how tokenization and
retrieval models affect search quality for Khmer, a language written without spaces between words.

## Contents

- [Overview](#overview)
- [Research questions](#research-questions)
- [Corpus](#corpus)
- [Methodology](#methodology)
- [Evaluation](#evaluation)
- [Search application](#search-application)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Repository structure](#repository-structure)
- [Project organisation](#project-organisation)
- [Deliverables](#deliverables)
- [Ethics and data use](#ethics-and-data-use)
- [Team](#team)

## Overview

**Information need.** Readers want to find Khmer news articles about a topic or event, but many Cambodian
news sites offer only limited search. Because Khmer is written without spaces between words, simple keyword
matching works poorly.

**Users.** Khmer-speaking news readers, students and researchers who type short topic queries.

**Goal.** Build a small search engine over a crawled Khmer news corpus and test which retrieval approach
works best.

## Research questions

1. **Tokenization.** How does Khmer word segmentation affect BM25 retrieval effectiveness when comparing
   whitespace-based tokenization with word segmentation using khmer-nltk?
2. **Retrieval model.** How do TF-IDF with cosine similarity and BM25 differ in ranking the same articles for
   the same queries, and why?
3. **Bonus.** Do dense or hybrid retrieval improve on BM25 for Khmer queries?

## Corpus

| Source | `source_site` | `doc_id` prefix | Crawled by |
|---|---|---|---|
| [Kampuchea Thmey](https://www.kampucheathmey.com/) | `kampucheathmey` | `kt_` | Sonika TANG |
| [DAP News](https://dap-news.com/) | `dapnews` | `dap_` | Veysean KEM |
| [Koh Santepheap](https://kohsantepheapdaily.com.kh/) | `kohsantepheap` | `ks_` | Gechty OENG |
| [CEN](https://cen.com.kh/) | `cen` | `cen_` | Sivmey KEO |

- **Size:** 2,400–3,750 articles across politics, economy, entertainment, sport, technology and life.
- **Responsible crawling:** one shared crawler that respects `robots.txt` and site terms, waits at least
  2 seconds between requests and sends a descriptive User-Agent. Each member writes only the settings for
  their own site.
- **Cleaning and deduplication:** page boilerplate (menus, footers, "read more" text) is removed, URLs are
  normalized and duplicate articles are removed or grouped.

### Data schema

Every crawler writes the same 11 fields to a JSON Lines file (UTF-8, one article per line). Missing values
are `null`. The full specification is in [`docs/data_dictionary.md`](docs/data_dictionary.md) and
[`schema/article_schema.json`](schema/article_schema.json).

| Field | Description |
|---|---|
| `doc_id` | Unique id: site prefix + article id, e.g. `dap_647045` |
| `url` | Article URL, shown as the source link |
| `source_site` | `kampucheathmey`, `dapnews`, `cen` or `kohsantepheap` |
| `title` | Headline |
| `body` | Article text, uncleaned (paragraphs joined by `\n`) |
| `author` | Byline, or `null` |
| `published_date` | `YYYY-MM-DD`, or `null` |
| `category` | The site's category the article was found under |
| `outlinks` | Links to other articles on the same site |
| `crawled_at` | Date and time the page was fetched (ISO 8601 with time zone) |
| `crawled_by` | Member who crawled it |

The cleaned corpus `data/processed/corpus_v1.jsonl` adds `body_clean` (normalized text without boilerplate)
and `near_dup_group` (shared id for near-duplicate articles).

## Methodology

### 1. Text preparation and tokenization

All text is normalized the same way for documents and queries: Unicode NFC, handling of zero-width
characters, mapping of Khmer digits to 0–9, and removal of punctuation and Khmer stop words. Two token
representations are built:

- **Whitespace-only baseline** (`whitespace`): splits on existing whitespace without a Khmer word segmenter.
- **Word segmentation** (`khmernltk`): applies khmer-nltk (version 1.6, pinned) for word segmentation.

The package version and every preprocessing setting are recorded in
[`config/preprocessing_config.json`](config/preprocessing_config.json).

### 2. Indexing and Boolean search

Our own inverted index stores, for every term, its document frequency and postings with term frequencies and
positions, together with document lengths. One index is built per tokenization. Boolean search supports
`AND`, `OR`, `NOT` and parentheses.

### 3. Retrieval models

- **BM25** with k1 = 1.2 and b = 0.75 (tuned on pilot queries only), on both tokenizations.
- **TF-IDF** vector-space model on the word-segmented text, ranked by cosine similarity.
- **Dense retrieval** *(bonus)*: queries and articles encoded with a multilingual sentence-embedding model
  such as LaBSE, ranked by cosine similarity.

## Evaluation

- **Queries:** about 30–50 realistic Khmer queries covering different categories, topics, entities and query
  lengths. Pilot queries used for debugging and tuning are kept separate from the final evaluation queries.
- **Pooling:** the top 10 results of every retrieval method are pooled per query; duplicate URLs are removed
  before annotation.
- **Relevance judgments:** each pooled query–document pair is judged on a graded scale (0 = not relevant,
  1 = partially relevant, 2 = highly relevant) by at least two members independently, without knowing which
  system produced the result. Disagreements are discussed and the final judgment is recorded.
- **Metrics:**

| Metric | What it measures |
|---|---|
| nDCG@10 | Ranking quality, taking graded relevance into account |
| Precision@10 | Proportion of relevant articles among the top 10 results |
| MRR@10 | How highly the first relevant article appears in the ranking |

## Search application

A simple web application (Streamlit) where users type a Khmer query, choose the search method (Boolean,
TF-IDF, BM25, and bonus methods when built) and see ranked results with headline, source site, date,
category, snippet and a link to the original article.

## Getting started

### Requirements

- Python 3.11 (the version used by CI). On macOS: `brew install python@3.11`.
- Git, and access to this repository.

### Installation

```bash
git clone https://github.com/veysean/khmer-news-search-engine.git
cd khmer-news-search-engine
python3.11 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Usage

Run every command from the repository root with `python -m ...` so the project imports resolve. Steps that
are still being implemented are marked with the issue that delivers them.

```bash
# 1. Crawl one site -> data/raw/raw_<site>.jsonl
#    Re-run to resume; raw HTML is cached in data/raw/html/
python -m crawler.run_crawl --site cen --by Sivmey

# 2. Check a crawl file against the 11-field schema
python -m schema.validate data/raw/raw_cen.jsonl

# 3. Clean, deduplicate and build the corpus -> data/processed/corpus_v1.jsonl    (#8)
python -m preprocessing.clean

#    Tokenize with khmer-nltk -> data/processed/corpus_v1_tokens.jsonl (+ _nostop.jsonl)
python -m preprocessing.tokenize_corpus
#    Token statistics and plots -> docs/data_log/tokenization_eda.md, docs/figures/tokenization/
python -m preprocessing.token_stats

# 4. Build one inverted index per tokenization -> data/index/<tokenizer>.json      (#14)
python -m indexing.build_index

# 5. Run every method on the queries, then score the runs                          (#30)
python -m evaluation.evaluate run      # -> data/runs/<method>_<tokenizer>.tsv
python -m evaluation.evaluate score

# 6. Start the search application                                                  (#18)
streamlit run demo/app.py
```

Site keys for `--site` are `kampucheathmey`, `dapnews`, `kohsantepheap` and `cen`; `--by` is the member's
first name.

## Repository structure

Files marked *(planned)* are created by the issue shown.

```
khmer-news-search-engine/
├── common/                  # Shared constants (sites, members, 11 fields), paths, JSON Lines helpers
├── config/
│   ├── crawl_config.json          # User-Agent, delay, retries
│   └── preprocessing_config.json  # Normalization, tokenizers, stop words, BM25 and dedup settings
├── crawler/
│   ├── core/                # Shared crawler: robots.txt, rate limit, HTML cache, crawl loop
│   ├── sites/               # One settings file per site (listing pages, pagination, selectors)
│   └── run_crawl.py         # Crawl entry point
├── schema/
│   ├── article_schema.json  # The 11-field schema
│   └── validate.py          # Checks a JSON Lines file against the schema
├── preprocessing/
│   ├── normalize.py         # Unicode, zero-width characters, Khmer digits
│   ├── tokenization.py      # khmer-nltk tokenizer, analyze()
│   ├── clean.py             # Boilerplate removal and corpus builder
│   ├── tokenize_corpus.py   # Tokenized corpus, with and without stop words
│   ├── token_stats.py       # Token statistics and plots
│   ├── dedup.py             # Exact and near-duplicate detection (planned, #8)
│   ├── stopwords_km.txt     # Khmer stop words (KSW core list, checked on the corpus)
│   └── stopwords_en.txt     # English stop words (NLTK)
├── indexing/
│   ├── inverted_index.py    # Positional inverted index
│   ├── boolean_search.py    # AND / OR / NOT / parentheses
│   └── build_index.py       # Builds one index per tokenization
├── retrieval/
│   ├── tfidf.py             # TF-IDF with cosine similarity
│   ├── bm25.py              # BM25
│   └── search.py            # One entry point for every method (used by the app and evaluation)
├── evaluation/
│   ├── metrics.py           # nDCG@10, P@10, MRR@10
│   ├── files.py             # Query, qrels and run file formats
│   ├── evaluate.py          # Runs every method and scores the runs
│   ├── pool.py              # Pooling and judging sheets (planned, #24)
│   └── qrels.py             # Merges judgments, Cohen's kappa (planned, #29)
├── demo/
│   └── app.py               # Streamlit search application (planned, #18)
├── data/                    # raw/, processed/ and runs/ are created by the pipeline
│   ├── raw/                 # One crawl file per site (HTML cache in raw/html/ is not committed)
│   ├── processed/           # corpus_v1.jsonl and corpus statistics
│   ├── queries/             # Test and pilot queries
│   ├── judgments/           # Relevance judgments and qrels.tsv
│   └── runs/                # Ranked results per method
├── docs/
│   └── data_dictionary.md   # Field definitions and file formats
├── .github/workflows/ci.yml # Lint, format check and tests on every pull request
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Development tools (ruff, pytest, jsonschema)
└── pyproject.toml           # Tool settings (ruff, pytest)
```

## Project organisation

The work is planned as GitHub issues grouped into milestones. The pinned
[Roadmap issue (#38)](https://github.com/veysean/khmer-news-search-engine/issues/38) lists every task in order.

| Milestone | Scope |
|---|---|
| 0 Setup | Project blueprint, CI and documentation |
| 1 Crawl | One crawl per site, to quota |
| 2 Corpus | Cleaning, preprocessing and `corpus_v1`, done together by the whole team |
| 3 Search methods | Inverted index, Boolean search, BM25, TF-IDF, search application |
| 4 Evaluation | Queries, pooling, judgments, metrics, comparisons |
| 5 Report | Report sections and slides |
| Bonus | Dense retrieval (LaBSE), only if time allows |

### Contributing

Each issue lists the only files it may change, so pull requests do not conflict.

1. Create a branch from `main` named `<issue number>-<short-name>`.
2. Commit only the files listed in the issue.
3. Before pushing, run `ruff check .`, `ruff format .` and `pytest -m "not slow"` (CI runs the same checks).
4. Open a pull request whose description starts with `Closes #<issue number>`. A reviewer is chosen when
   the task is done; the pull request is merged after approval and a green CI run.

## Deliverables

1. A documented crawler and a versioned corpus snapshot.
2. A cleaned, deduplicated JSON dataset with a data dictionary.
3. Search indexes and implementations for BM25, TF-IDF and multilingual dense retrieval (bonus).
4. A documented Khmer query set and relevance-judgment file.
5. An evaluation report comparing tokenization and retrieval approaches.
6. A search demo showing ranked headlines, source, publication date, snippet and category.
7. Source code, setup instructions, final report and presentation slides.

## Ethics and data use

The crawler respects `robots.txt`, website terms and request limits, and each site's rules are recorded
before crawling. Article content remains the property of the original publishers: the corpus is used only
for this course project, only what is permitted is stored and shared, and the original sources are cited in
the report.

## Team

| Member | Site crawled | Main responsibility |
|---|---|---|
| All members | — | Data preprocessing and tokenization |
| Sonika TANG | Kampuchea Thmey | Evaluation metrics and search application |
| Veysean KEM | DAP News | BM25 and the tokenization comparison |
| Gechty OENG | Koh Santepheap | TF-IDF with cosine similarity |
| Sivmey KEO | CEN | Inverted index and Boolean search |
