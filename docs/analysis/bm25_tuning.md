# BM25 parameter tuning on pilot queries (#31)

Results from `python -m evaluation.tune_bm25 score`, which writes
per-query and mean nDCG@10 to
[`data/runs/bm25_tuning.tsv`](../../data/runs/bm25_tuning.tsv). If the
results change, update this page from that file.

## Objective

BM25 has two parameters: `k1` (term-frequency saturation) and `b`
(document-length normalization). We test 12 combinations, k1 ∈ {0.9,
1.2, 1.5, 2.0} × b ∈ {0.5, 0.75, 0.9}, to find the one with the highest
mean nDCG@10, and compare it with the default k1 = 1.2, b = 0.75.

## Dataset and Methodology

-   **Queries:** 12 pilot queries, 3 per team member. The test queries
    and test judgments are not used.
-   **Index:** the existing `khmernltk` inverted index. k1 and b are
    applied at query time, so the index is built once.
-   **Relevance labels:** 135 query–document pairs on a 0/1/2 scale (0
    not relevant, 1 partially relevant, 2 highly relevant), covering the
    top 10 documents of every configuration. Each pair was judged by two
    team members who did not write the query.
-   **Judge agreement:** exact agreement was 82.2% for the three-level
    relevance labels and 94.8% after converting labels to relevant/not
    relevant. Cohen's kappa was 0.6590 (graded) and 0.7296 (binary).
-   **Disagreements:** 24 pairs, resolved with the team's rule
    `rel = ceil((rel_a + rel_b) / 2)` (the mean of the two labels,
    rounded up) rather than re-judged. 17 received label 2 and 7
    received label 1. This is a deterministic team rule, not independent
    adjudication; rounding up favors the higher relevance label.
-   **Metric:** nDCG@10 with graded gains
    (`evaluation.metrics.ndcg_at_k`), averaged over the 12 queries.

## Results

| k1 | b | Mean nDCG@10 | Δ vs default |
|---|---|---|---|
| 0.9 | 0.5 | 0.9567 | +0.0038 |
| 0.9 | 0.75 | 0.9529 | +0.0000 |
| 0.9 | 0.9 | 0.9582 | +0.0053 |
| 1.2 | 0.5 | 0.9572 | +0.0043 |
| 1.2 | 0.75 | 0.9529 (default) | +0.0000 |
| 1.2 | 0.9 | 0.9582 | +0.0053 |
| 1.5 | 0.5 | **0.9607** | +0.0078 |
| 1.5 | 0.75 | 0.9568 | +0.0040 |
| 1.5 | 0.9 | 0.9568 | +0.0040 |
| 2.0 | 0.5 | 0.9603 | +0.0074 |
| 2.0 | 0.75 | 0.9568 | +0.0040 |
| 2.0 | 0.9 | 0.9565 | +0.0037 |

## Best Configuration

**k1 = 1.5, b = 0.5**, mean nDCG@10 **0.9607**, against 0.9529 for the
default k1 = 1.2, b = 0.75 (+0.0078).

Per query it is better on 4, equal on 6 and worse on 2 of the 12
queries. Most of the gain comes from one query, ge-13 (+0.0866), which
alone raises the mean by +0.0072.

## Conclusion

All 12 configurations score between 0.9529 and 0.9607, so on this data
the choice of k1 and b changes mean nDCG@10 only slightly.

The best pilot configuration is **not adopted as the project default**.
The improvement is small (+0.0078) and comes mostly from a single query,
and 12 pilot queries are too few to show that it is real; the parameters
were also tuned and measured on the same queries.