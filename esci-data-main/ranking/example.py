import os
import pandas as pd
from collections import defaultdict
from ndcg import ndcg
from bm25 import bm25
from rerank import rerank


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
        'E': 1.0,
        'S': 0.1,
        'C': 0.01,
        'I': 0.0,
    }
    """ 1. Load data """
    df_examples = pd.read_parquet(os.path.join(
        '../shopping_queries_dataset/shopping_queries_dataset_examples.parquet'))
    df_products = pd.read_parquet(os.path.join(
        '../shopping_queries_dataset/shopping_queries_dataset_products.parquet'))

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
    df_examples_products[col_gain] = df_examples_products[col_esci_label].apply(
        lambda esci_label: esci_label2gain[esci_label])

    features_product = df_examples_products[col_product_title].to_list()

    query2relevance = defaultdict(dict)
    for _, row in df_examples_products.iterrows():
        query = row[col_query]
        product = row[col_product_title]
        label = row[col_gain]
        query2relevance[query][product] = label

    sampled_queries="iphone charger cable"

    top_result = bm25(features_product, sampled_queries, top_k=100)

    for i in top_result:
        query = i["query"]
        rerank_result = rerank(i)
        products = [p for p, _ in rerank_result]

    print(sampled_queries,[p for p in products[:5]])


if __name__ == "__main__":
    main()
