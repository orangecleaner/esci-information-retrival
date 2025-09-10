
from sentence_transformers import SentenceTransformer, InputExample, losses,evaluation
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from sentence_transformers import CrossEncoder

from sys import argv



def main():

    """ 0. Init variables """
    col_query = "query"
    col_query_id = "query_id"
    col_product_id = "product_id" 
    col_product_title = "product_title"
    col_product_locale = "product_locale"
    col_esci_label = "esci_label" 
    col_small_version = "small_version"
    col_split = "split"
    col_gain = 'gain'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    esci_label2gain = {
        'E' : 1.0,
        'S' : 0.1,
        'C' : 0.01,
        'I' : 0.0,
    }
    
    """ 1. Load data """    
    df_examples = pd.read_parquet('../shopping_queries_dataset/shopping_queries_dataset_examples.parquet')
    df_products = pd.read_parquet('../shopping_queries_dataset/shopping_queries_dataset_products.parquet')
    df_examples_products = pd.merge(
        df_examples,
        df_products,
        how='left',
        left_on=[col_product_locale, col_product_id],
        right_on=[col_product_locale, col_product_id]
    )
    df_examples_products = df_examples_products[df_examples_products[col_small_version] == 1]
    df_examples_products = df_examples_products[df_examples_products[col_split] == "train"]
    df_examples_products = df_examples_products[df_examples_products[col_product_locale] == 'us']
    df_examples_products[col_gain] = df_examples_products[col_esci_label].apply(lambda esci_label: esci_label2gain[esci_label])
    print(len(df_examples_products))
    list_query_id = df_examples_products[col_query_id].unique()
    dev_size = 1000 / len(list_query_id)
    list_query_id_train, list_query_id_dev = train_test_split(list_query_id, test_size=dev_size, random_state=42)
    
    df_examples_products = df_examples_products[[col_query_id, col_query, col_product_title, col_gain]]
    df_train = df_examples_products[df_examples_products[col_query_id].isin(list_query_id_train)]
    df_dev = df_examples_products[df_examples_products[col_query_id].isin(list_query_id_dev)]

    train_samples = []
    for (_, row) in df_train.iterrows():
        train_samples.append(InputExample(texts=[row[col_query], row[col_product_title]], label=float(row[col_gain])))
    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=20, drop_last=True)

    sentences1 = df_dev[col_query].tolist()
    sentences2 = df_dev[col_product_title].tolist()
    scores = df_dev[col_gain].astype(float).tolist()
    # evaluator = CECorrelationEvaluator(sentences1, sentences2, scores, name='dev-eval')
    


    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", num_labels=1)
    evaluation_steps = 5000
    num_epochs = 2
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
    lr = 2e-5
    """ 4. Train Cross-encoder model """
    model.fit(
        train_dataloader=train_dataloader,
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        output_path="./output_1/reranker-model",
        optimizer_params={'lr': lr},
    )
    model.save("./output_1/reranker-model")
    # model = CrossEncoder("./output_1/reranker-model")  
    # eval_result=evaluator(model, output_path="./output_1/reranker-model")
    # for metric, value in eval_result.items():
    #     print(f"{metric}: {value:.4f}")

    

if __name__ == "__main__": 
    main()