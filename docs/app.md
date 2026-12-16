# Search application

A Streamlit demo for searching the cleaned corpus (`data/processed/corpus_v1.jsonl`, 3,726 articles from
Kampuchea Thmey, DAP News, CEN and Koh Santepheap) with any merged retrieval method.

![BM25 results for ការបោះឆ្នោត](figures/app_search.png)

## Run

From the repository root:

```bash
pip install -r requirements.txt          # includes streamlit
python -m indexing.build_index           # once: builds data/index/khmernltk.json
streamlit run demo/app.py
```

Then open <http://localhost:8501>. The first load takes a few seconds while the corpus and index are read.

## Use

1. Pick a **search method** in the sidebar. The list comes from `retrieval.search.METHODS`, so new methods
   appear automatically.
2. Choose the **number of results** (5–50, default 10).
3. Type a Khmer query and press Enter.

| Method | Ranking | Query syntax |
|---|---|---|
| Boolean | Unranked; newest first | Uppercase `AND`, `OR`, `NOT` and parentheses, e.g. `ស៊ីហ្គេម AND (បាល់ទាត់ OR គុនខ្មែរ)`. Adjacent words are ANDed. |
| TF-IDF | Cosine similarity | Free text |
| BM25 | BM25 score | Free text |

The tokenizer is always `khmernltk`, the same analyzer used to build the index.

## What is shown

All fields come from the cleaned corpus.

| Page | Fields |
|---|---|
| Results | rank, `title` (click to open the article), `source_site`, `author`, `published_date` |
| Article | `title`, `source_site`, `author`, `published_date`, the full `body_clean` in paragraphs, and **Source**: the article's `url` on the original website (opens in a new tab) |

**← Back to results** on the article page returns to the same search; the browser's Back button works too.

![Article page](figures/app_article.png)

Searches and articles have their own links, so they can be shared or bookmarked:

- search: `http://localhost:8501/?q=ការបោះឆ្នោត&method=bm25&k=10`
- article: `http://localhost:8501/?doc=dap_351789`

## Errors

- **Index not found**: run `python -m indexing.build_index`.
- **Invalid query**: a malformed Boolean query, e.g. `( AND`.
- **No results found**: no article matches the query.
- **Article not found**: the `doc` id in the link is not in the corpus.
