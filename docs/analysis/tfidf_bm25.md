# TF-IDF vs BM25: Ranking Comparison

## 1. Objective

This analysis compares the document rankings produced by TF-IDF with cosine similarity and BM25 using the same 40 test queries and Khmer NLP tokenizer (`khmernltk`).

The objectives are to:

- Measure the overlap between the top-10 results from both models.
- Examine ranking differences using representative queries.
- Compare the relevance of retrieved documents using the existing relevance judgments.
- Explain how the scoring mechanisms of TF-IDF and BM25 contribute to ranking differences.

## 2. Experimental Setup

| Configuration | Value |
|---|---|
| Dataset | Khmer news corpus |
| Test queries | 40 |
| Tokenizer | `khmernltk` |
| Retrieval models | TF-IDF and BM25 |
| Ranking cutoff | Top 10 |
| TF-IDF similarity | Cosine similarity |
| BM25 parameters | \(k_1 = 1.2,\ b = 0.75\) |
| Relevance labels | 0 (Not relevant), 1 (Partially relevant), 2 (Highly relevant) |

Both models use the same test queries, corpus, tokenizer, and relevance judgments to ensure a fair comparison.

## 3. Top-10 Ranking Overlap

To measure how similar the retrieved document sets are, we use Jaccard similarity:

\[
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

Where:

- \(A\) is the set of top-10 documents retrieved by TF-IDF.
- \(B\) is the set of top-10 documents retrieved by BM25.
- \(A\cap B\) represents documents retrieved by both models.
- \(A\cup B\) represents all unique documents retrieved by either model.

### Overall Results

| Measurement | Result |
|---|---:|
| Number of test queries | 40 |
| Ranking cutoff | Top 10 |
| Mean Jaccard overlap | **0.5654** |
| Queries with identical top-10 sets | 3 |
| Queries with different top-10 sets | 37 |

The mean Jaccard overlap of **0.5654** indicates moderate similarity between the document sets retrieved by TF-IDF and BM25.

Only three queries (`ge-04`, `si-06`, and `so-03`) have identical top-10 document sets. However, identical document sets do not necessarily mean identical ranking orders.

### Per-Query Overlap

| Query | Shared Documents | Jaccard Overlap |
|---|---:|---:|
| ge-01 | 8 | 0.6667 |
| ge-02 | 8 | 0.6667 |
| ge-03 | 6 | 0.4286 |
| ge-04 | 10 | 1.0000 |
| ge-05 | 7 | 0.5385 |
| ge-06 | 8 | 0.6667 |
| ge-07 | 7 | 0.5385 |
| ge-08 | 9 | 0.8182 |
| ge-09 | 8 | 0.6667 |
| ge-10 | 7 | 0.5385 |
| si-01 | 7 | 0.5385 |
| si-02 | 3 | 0.1765 |
| si-03 | 9 | 0.8182 |
| si-04 | 4 | 0.2500 |
| si-05 | 7 | 0.5385 |
| si-06 | 10 | 1.0000 |
| si-07 | 4 | 0.2500 |
| si-08 | 8 | 0.6667 |
| si-09 | 5 | 0.3333 |
| si-10 | 6 | 0.4286 |
| so-01 | 8 | 0.6667 |
| so-02 | 6 | 0.4286 |
| so-03 | 10 | 1.0000 |
| so-04 | 8 | 0.6667 |
| so-05 | 7 | 0.5385 |
| so-06 | 6 | 0.4286 |
| so-07 | 7 | 0.5385 |
| so-08 | 7 | 0.5385 |
| so-09 | 3 | 0.1765 |
| so-10 | 3 | 0.1765 |
| ve-01 | 7 | 0.5385 |
| ve-02 | 6 | 0.4286 |
| ve-03 | 8 | 0.6667 |
| ve-04 | 9 | 0.8182 |
| ve-05 | 5 | 0.3333 |
| ve-06 | 7 | 0.5385 |
| ve-07 | 6 | 0.4286 |
| ve-08 | 9 | 0.8182 |
| ve-09 | 9 | 0.8182 |
| ve-10 | 7 | 0.5385 |
| **Mean** | | **0.5654** |

## 4. Detailed Ranking Comparison

Five representative queries are selected to illustrate different ranking behaviors, including low, moderate, and high overlap.

### 4.1 Query `si-02`: ហ៊ុន ម៉ាណែត

**Jaccard overlap: 0.1765**

| Rank | TF-IDF Document | Rel. | BM25 Document | Rel. |
|---:|---|---:|---|---:|
| 1 | dap_347454 | 2 | cen_927523 | 2 |
| 2 | cen_928298 | 2 | ks_1880675 | 2 |
| 3 | cen_906027 | 2 | cen_928629 | 2 |
| 4 | cen_929801 | 2 | kt_1197126 | 2 |
| 5 | dap_352759 | 2 | kt_1218931 | 2 |
| 6 | kt_1218931 | 2 | dap_347454 | 2 |
| 7 | dap_348765 | 1 | kt_1169375 | 1 |
| 8 | ks_2149971 | 2 | kt_1170574 | 2 |
| 9 | dap_428870 | 2 | cen_906027 | 2 |
| 10 | ks_2108022 | 2 | ks_1881559 | 2 |

**Observations:**

- Only 3 documents are shared between the two top-10 result sets.
- TF-IDF and BM25 retrieve substantially different articles.
- Both models retrieve 9 highly relevant documents and 1 partially relevant document.

**Analysis:**

Although both models return mostly relevant documents, they select different articles for the same query. This demonstrates that retrieval models can achieve similar relevance quality while producing substantially different result sets.

### 4.2 Query `so-06`: ជំងឺទឹកនោមផ្អែម

**Jaccard overlap: 0.4286**

| Rank | TF-IDF Document | Rel. | BM25 Document | Rel. |
|---:|---|---:|---|---:|
| 1 | ks_2293797 | 2 | dap_9778 | 2 |
| 2 | dap_9778 | 2 | ks_2293797 | 2 |
| 3 | ks_2257327 | 2 | kt_1164810 | 1 |
| 4 | kt_1164810 | 1 | kt_1159007 | 1 |
| 5 | ks_2288325 | 2 | dap_300110 | 2 |
| 6 | ks_2316805 | 2 | dap_445479 | 0 |
| 7 | ks_2284020 | 0 | kt_1133992 | 1 |
| 8 | ks_2299845 | 1 | ks_2286653 | 2 |
| 9 | ks_2286653 | 2 | ks_2257327 | 2 |
| 10 | dap_300110 | 2 | cen_563006 | 1 |

**Observations:**

- The models share 6 documents.
- TF-IDF retrieves 7 highly relevant documents.
- BM25 retrieves 5 highly relevant documents.
- Both models retrieve one irrelevant document.

**Analysis:**

TF-IDF retrieves more highly relevant documents in this particular top-10 ranking. Both models identify strong results, but they differ in their ranking positions and in which additional documents they retrieve.

This example shows that BM25 does not necessarily outperform TF-IDF for every individual query.

### 4.3 Query `so-08`: ក្លឹបភ្នំពេញក្រោន

**Jaccard overlap: 0.5385**

| Rank | TF-IDF Document | Rel. | BM25 Document | Rel. |
|---:|---|---:|---|---:|
| 1 | kt_1206987 | 0 | kt_1201188 | 2 |
| 2 | kt_1206689 | 2 | kt_1209394 | 2 |
| 3 | kt_1201188 | 2 | kt_1200495 | 2 |
| 4 | kt_1200495 | 2 | kt_1198821 | 2 |
| 5 | kt_1190856 | 2 | kt_1198214 | 2 |
| 6 | kt_1210813 | 0 | kt_1198698 | 2 |
| 7 | kt_1198698 | 2 | kt_1190856 | 2 |
| 8 | kt_1211104 | 2 | kt_1206689 | 2 |
| 9 | kt_1209394 | 2 | kt_1207135 | 2 |
| 10 | kt_1198821 | 2 | kt_1205656 | 2 |

**Observations:**

- The models share 7 documents.
- TF-IDF retrieves 8 highly relevant documents and 2 irrelevant documents.
- BM25 retrieves 10 highly relevant documents.
- TF-IDF ranks an irrelevant document first, while BM25 ranks a highly relevant document first.

**Analysis:**

BM25 performs better for this particular query based on the relevance judgments. This example demonstrates that differences in scoring mechanisms can affect not only ranking order but also the relevance quality of the retrieved top-10 results.

### 4.4 Query `so-01`: បង្ក្រាបគ្រឿងញៀន

**Jaccard overlap: 0.6667**

| Rank | TF-IDF Document | Rel. | BM25 Document | Rel. |
|---:|---|---:|---|---:|
| 1 | cen_929611 | 2 | cen_929903 | 2 |
| 2 | cen_929903 | 2 | cen_929611 | 2 |
| 3 | cen_931004 | 2 | cen_931004 | 2 |
| 4 | cen_930861 | 2 | kt_1180989 | 0 |
| 5 | cen_929639 | 1 | cen_929121 | 2 |
| 6 | cen_930741 | 2 | cen_930798 | 2 |
| 7 | cen_930798 | 2 | cen_930861 | 2 |
| 8 | kt_1180989 | 0 | cen_929639 | 1 |
| 9 | cen_773086 | 1 | cen_773086 | 1 |
| 10 | cen_931087 | 2 | cen_929716 | 2 |

**Observations:**

- The models share 8 documents.
- Both retrieve 7 highly relevant, 2 partially relevant, and 1 irrelevant document.
- TF-IDF ranks `cen_929611` first, while BM25 ranks `cen_929903` first.

**Analysis:**

Both models produce similar relevance distributions, but their ranking orders differ. This suggests that both scoring methods identify relevant articles while assigning different importance to the matching terms and document characteristics.

### 4.5 Query `so-03`: ព្រែកជីកហ្វូណនតេជោ

**Jaccard overlap: 1.0000**

| Rank | TF-IDF Document | Rel. | BM25 Document | Rel. |
|---:|---|---:|---|---:|
| 1 | dap_424203 | 2 | dap_408697 | 2 |
| 2 | dap_408697 | 2 | dap_424203 | 2 |
| 3 | kt_1202930 | 2 | kt_1202930 | 2 |
| 4 | dap_427678 | 0 | dap_410233 | 1 |
| 5 | dap_429362 | 0 | dap_429362 | 0 |
| 6 | dap_410233 | 1 | dap_428276 | 1 |
| 7 | dap_428276 | 1 | dap_427678 | 0 |
| 8 | ks_2028983 | 0 | ks_2028983 | 0 |
| 9 | ks_1932735 | 0 | ks_1932735 | 0 |
| 10 | ks_2254382 | 0 | ks_2254382 | 0 |

**Observations:**

- Both models retrieve exactly the same 10 documents.
- Their ranking orders are different.
- Both rank `dap_424203` and `dap_408697` at the top, but reverse their positions.

**Analysis:**

Both models identify the same candidate documents for this query, but their scoring functions produce different ranking orders. This demonstrates that identical top-10 document sets do not necessarily mean identical rankings.

## 6. Why Do TF-IDF and BM25 Produce Different Rankings?

The differences mainly come from their scoring mechanisms.

| Aspect | TF-IDF with Cosine Similarity | BM25 |
|---|---|---|
| Term frequency | Logarithmic TF weighting | Term-frequency saturation |
| Document length | Cosine vector normalization | Explicit document-length normalization |
| Term importance | Inverse document frequency (IDF) | IDF combined with term-frequency and length factors |
| Repeated terms | Additional occurrences increase TF weight logarithmically | Additional occurrences have diminishing contributions |

## 7. Comparison with Overall Evaluation Results

The previous evaluation experiment provides another perspective on retrieval quality.

### Evaluation Metrics

| Metric | TF-IDF | BM25 |
|---|---:|---:|
| nDCG@10 | 0.8724 | **0.8949** |
| P@10 | 0.7675 | **0.7850** |
| MRR@10 | 0.9437 | **0.9812** |

BM25 achieves higher scores across all three evaluation metrics.

- **nDCG@10:** BM25 provides better ranking quality when considering graded relevance.
- **P@10:** BM25 retrieves a higher proportion of relevant documents in the top 10.
- **MRR@10:** BM25 ranks the first relevant document higher on average.

### Difference Between Ranking Overlap and Retrieval Quality

The overlap analysis and evaluation metrics measure different aspects of retrieval:

- **Jaccard overlap:** Measures similarity between retrieved document sets.
- **nDCG@10:** Measures the quality of the ranking using graded relevance.
- **P@10:** Measures the proportion of relevant documents in the top 10.
- **MRR@10:** Measures the rank position of the first relevant document.

Therefore, low overlap does not necessarily indicate poor retrieval quality. Two models can retrieve different documents while both producing relevant results.

## 8. Conclusion

The comparison of TF-IDF with cosine similarity and BM25 across 40 test queries shows a mean top-10 Jaccard overlap of **0.5654**, indicating moderate similarity between their retrieved document sets.

The results demonstrate that the models sometimes retrieve different articles for the same query. For example, `si-02` has a low overlap of 0.1765, while `so-03` has a perfect overlap of 1.0000. Even when both models retrieve the same documents, their ranking orders can differ.

These differences are related to their scoring mechanisms. TF-IDF uses logarithmic term-frequency weighting and cosine vector normalization, whereas BM25 incorporates term-frequency saturation and explicit document-length normalization.

The relevance judgments also show that different rankings do not always mean different retrieval quality. BM25 performs better for `so-08`, while TF-IDF retrieves more highly relevant documents for `so-06`.

Overall, BM25 achieves slightly better results than TF-IDF across the evaluation metrics. This suggests that BM25 is more effective for this dataset and evaluation setup, although TF-IDF remains competitive.

The experiment demonstrates that ranking overlap and retrieval quality are different aspects of information retrieval performance.