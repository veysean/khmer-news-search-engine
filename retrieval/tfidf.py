"""TF-IDF retriever using cosine similarity.
Uses an existing InvertedIndex to retrieve and rank documents.

Formulas:
    w(t, d) = (1 + log10(tf)) * log10(N / df)
    w(t, q) = (1 + log10(qtf)) * log10(N / df)

    score(q, d) = (q . d) / (|q| * |d|)
"""

from collections.abc import Sequence
from collections import Counter, defaultdict
from math import log10, sqrt

from indexing.inverted_index import InvertedIndex


class TfidfRetriever:
    def __init__(self, index: InvertedIndex):
        self.index = index
        self.doc_norms = defaultdict(float)

        N = index.num_docs # total document
        if N == 0:
            return

        # precompute the vector norm
        for term in index.vocabulary():
            df = index.df(term)
            idf = log10(N / df)

            for posting in index.postings(term):
                weight = (1 + log10(posting.tf)) * idf 
                self.doc_norms[posting.doc_id] += weight ** 2

        # convert square norms into vector lengths
        self.doc_norms = {
            doc_id: sqrt(norm)
            for doc_id, norm in self.doc_norms.items()
        }

    def search(
            self, query_tokens: Sequence[str], k: int = 10
        ) -> list[tuple[str, float]]:

        if k <= 0 or self.index.num_docs == 0:
            return []

        N = self.index.num_docs
        # tf of the query term
        query_tf = Counter(query_tokens)

        # calculate tf-idf weights for the query terms
        query_weights = {}

        for term, qtf in query_tf.items():
            df = self.index.df(term)

            # Ignore term that do not exist in the index
            if df == 0:
                continue

            idf = log10(N / df)

            query_weights[term] = (1 + log10(qtf)) * idf

        #calculate the query vector L2 norm
        query_norm = sqrt(sum(weight ** 2 for weight in query_weights.values()))

        if query_norm == 0:
            return []
        
        # calculate dot product between query and document
        dot_products = defaultdict(float)

        for term, query_weight in query_weights.items():
            idf = log10(N / self.index.df(term))

            for posting in self.index.postings(term):
                doc_weight = (1 + log10(posting.tf)) * idf

                dot_products[posting.doc_id] += query_weight * doc_weight

            # calculate the cosine similiarity
        results = []
        for doc_id, dot_products in dot_products.items():
            doc_norm = self.doc_norms[doc_id]

            if doc_norm == 0:
                continue

            score = dot_products / (query_norm * doc_norm)
            if score > 0:
                results.append((doc_id, score))
        # sort score and document ID
        results.sort(key=lambda item: (-item[1], item[0]))

        return results[:k]


