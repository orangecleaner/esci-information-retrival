
import argparse
import numpy as np
import math
import os
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
from collections import defaultdict
from rank_bm25 import BM25Okapi

# es = Elasticsearch("http://localhost:9200")


def main():
    

    """ 0. Init variables """
    col_query = "query"
    col_query_id = "query_id"
    col_product_id = "product_id" 
    col_product_title = "product_title"
    col_product_locale = "product_locale"
    col_small_version = "small_version"
    col_esci_label = "esci_label"
    col_split = "split"
    col_scores = "scores"
    col_gain = 'gain'

    esci_label2gain = {
        'E' : 1.0,
        'S' : 0.1,
        'C' : 0.01,
        'I' : 0.0,
    }
    """ 1. Load data """    
    df_examples = pd.read_parquet(os.path.join('../shopping_queries_dataset/shopping_queries_dataset_examples.parquet'))
    df_products = pd.read_parquet(os.path.join('../shopping_queries_dataset/shopping_queries_dataset_products.parquet'))


    df_examples_products = pd.merge(
        df_examples,
        df_products,
        how='left',
        left_on=[col_product_locale, col_product_id],
        right_on=[col_product_locale, col_product_id]
    )

    df_examples_products = df_examples_products[df_examples_products[col_small_version] == 1]
    df_examples_products = df_examples_products[df_examples_products[col_split] == "test"]
    df_examples_products = df_examples_products[df_examples_products[col_product_locale] == 'us']
    df_examples_products[col_gain] = df_examples_products[col_esci_label].apply(lambda esci_label: esci_label2gain[esci_label])
    df_examples_products = df_examples_products.sample(n=1000, random_state=42)
    
    features_query = df_examples_products[col_query].to_list()
    features_product = df_examples_products[col_product_title].to_list()
    n_examples = len(features_query)
    scores = np.zeros(n_examples)

    query2relevance = defaultdict(dict)
    for _,row in df_examples_products.iterrows():
        query=row[col_query]
        product=row[col_product_title]
        label=row[col_gain]
        query2relevance[query][product] = label

    def dcg(relevances):
        return sum(
            rel / math.log2(idx + 2)
            for idx, rel in enumerate(relevances)
            if rel is not None
        )

    
    def ndcg(relevances,k):
        relevances = relevances[:k]
        if not relevances:
            return 0.0
        dcg_score = dcg(relevances)
        ideal_relevances = sorted(relevances, reverse=True)
        idcg_score = dcg(ideal_relevances)
        return dcg_score / idcg_score if idcg_score > 0 else 0.0
    


    """ 2. Prepare Cross-encoder model """
    tokenized_corpus = [title.lower().split() for title in features_product]
    bm25_model = BM25Okapi(tokenized_corpus)



    """ 3. Generate hypothesis """

    model = SentenceTransformer("output/reranker-model")
    def rerank(result):
        candidate_titles=result["top_k_products"]
        query=result["query"]
        query_emb = model.encode(query, convert_to_tensor=True)
        product_embs = model.encode(candidate_titles, convert_to_tensor=True)
        scores = util.cos_sim(query_emb, product_embs)[0]
        ranked = sorted(zip(candidate_titles, scores), key=lambda x: x[1], reverse=True)[:5]
            
        return ranked


    bm25_matrix=[]
    for query in features_query:
        tokenized_query = query.lower().split()
        scores = bm25_model.get_scores(tokenized_query)
        bm25_matrix.append(scores)
    
    bm25_result=np.array(bm25_matrix)

    top_k=20
    top_result=[]
    for index,score in enumerate(bm25_result):
        top_index=np.argsort(score)[::-1][:top_k]
        top_product=[features_product[i] for i in top_index]
        top_result.append({
            "query": features_query[index],
            "top_k_products": top_product
        })

    num=0
    n_total=0.0
    for i in top_result:
        query=i["query"]
        rerank_result=rerank(i)
        products=[p for p,_ in rerank_result] 
        relevence=[query2relevance.get(query,{}).get(p,0.0) for p in products]
        n=ndcg(relevence,5)
        n_total+=n
        num+=1

    avg=n_total/num
    print(avg)
if __name__ == "__main__": 
    main()