# Data dictionary

All JSONL files are UTF-8, one JSON object per line, written with `ensure_ascii=False`.
Missing values are `null`, never `""`. An empty list is `[]`.

## Raw crawl: `data/raw/raw_<source_site>.jsonl`

Exactly these 11 fields, in this order. Machine-readable version: `schema/article_schema.json`.
Check a file with `python -m schema.validate <file>`.

| Field | Type | Rule | Example |
|---|---|---|---|
| `doc_id` | string | prefix `kt_` / `dap_` / `cen_` / `ks_` matching `source_site` + the site's own article id | `dap_123456` |
| `url` | string | normalized article URL on the site's domain | `https://www.dap-news.com/economic/2025/03/15/123456` |
| `source_site` | string | `kampucheathmey` \| `dapnews` \| `cen` \| `kohsantepheap` | `dapnews` |
| `title` | string | non-empty | |
| `body` | string | article text only, paragraphs joined by `\n`, not cleaned, non-empty | |
| `author` | string \| null | | `null` |
| `published_date` | string \| null | `YYYY-MM-DD`, a real date | `2025-03-15` |
| `category` | string | slug of the **listing page** the article was found on (`[a-z0-9_-]`) | `economy` |
| `outlinks` | list of strings | same-site article URLs on the page, normalized, unique, without the page itself | `[]` |
| `crawled_at` | string | ISO 8601 with timezone | `2026-11-20T14:03:00+07:00` |
| `crawled_by` | string | `Sonika` \| `Veysean` \| `Sivmey` \| `Gechty` | `Veysean` |

## Tokenized corpus: `data/processed/corpus_v1_tokens.jsonl` and `corpus_v1_tokens_nostop.jsonl`

Built by `python -m preprocessing.tokenize_corpus` from `corpus_v1.jsonl`; same records, same order.
Each article is analyzed as `title + "\n" + body_clean`.

| File | Tokens |
|---|---|
| `corpus_v1_tokens.jsonl` | normalized, tokenized, punctuation removed |
| `corpus_v1_tokens_nostop.jsonl` | the same, Khmer and English stop words removed (= `analyze()`, used for indexing) |

| Field | Type | Rule |
|---|---|---|
| `doc_id`, `url`, `source_site`, `title`, `author`, `published_date` | | copied from `corpus_v1.jsonl` |
| `tokens` | list of strings | khmer-nltk 1.6 `word_tokenize` |
