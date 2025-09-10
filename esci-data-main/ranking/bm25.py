import numpy as np
from rank_bm25 import BM25Okapi



def bm25(features_product, features_query, top_k):
    tokenized_corpus = [title.lower().split() for title in features_product]
    bm25_model = BM25Okapi(tokenized_corpus)

    bm25_matrix = []
    for query in features_query:
        tokenized_query = query.lower().split()
        scores = bm25_model.get_scores(tokenized_query)
        bm25_matrix.append(scores)

    bm25_result = np.array(bm25_matrix)

    top_result = []
    for index, score in enumerate(bm25_result):
        top_index = np.argsort(score)[::-1][:top_k]
        top_product = [features_product[i] for i in top_index]
        top_result.append({
            "query": features_query[index],
            "top_k_products": top_product
        })

    return top_result
