import os
import pandas as pd
from collections import defaultdict
from ndcg import ndcg
from bm25 import bm25
from rerank import rerank
import random



def main():
    

    """ 0. Init variables """
    col_query = "query"
    col_product_id = "product_id" 
    col_product_title = "product_title"
    col_product_locale = "product_locale"
    col_small_version = "small_version"
    col_esci_label = "esci_label"
    col_split = "split"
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

    
    features_query = df_examples_products[col_query].to_list()
    features_product = df_examples_products[col_product_title].to_list()

    query2relevance = defaultdict(dict)
    for _,row in df_examples_products.iterrows():
        query=row[col_query]
        product=row[col_product_title]
        label=row[col_gain]
        query2relevance[query][product] = label

    unique_queries = list(set(features_query))
    sampled_queries = random.sample(unique_queries, 100)

    top_result=bm25(features_product,sampled_queries,top_k=100)

    num=0
    n_total_1=0.0
    n_total_3=0.0
    n_total_5=0.0
    n_total_10=0.0
    for i in top_result:
        query=i["query"]
        rerank_result=rerank(i)
        products=[p for p,_ in rerank_result] 
        relevence=[query2relevance.get(query,{}).get(p,0.0) for p in products]
        n_5=ndcg(relevence,5)
        n_1=ndcg(relevence,1)
        n_3=ndcg(relevence,3)
        n_10=ndcg(relevence,10)
        n_total_10+=n_10
        n_total_5+=n_5
        n_total_3+=n_3
        n_total_1+=n_1
        num+=1

    avg_1=n_total_1/num
    avg_3=n_total_3/num
    avg_5=n_total_5/num
    avg_10=n_total_10/num
    print(f"NDCG@1: {avg_1:.4f}, NDCG@3: {avg_3:.4f}, NDCG@5: {avg_5:.4f}, NDCG@10: {avg_10:.4f}")


if __name__ == "__main__": 
    main()