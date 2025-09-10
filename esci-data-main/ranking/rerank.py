from sentence_transformers import SentenceTransformer, util
from sentence_transformers import CrossEncoder
import torch


# model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
model = CrossEncoder("./output_1/reranker-model")
# model = SentenceTransformer("output/reranker-model")
def rerank(result):
    candidate_titles = result['top_k_products']
    query=result["query"]
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # query_emb = model.encode(query, convert_to_tensor=True).to(device)
    # product_embs = model.encode(candidate_titles, convert_to_tensor=True).to(device)
    # scores = util.cos_sim(query_emb, product_embs)[0]
    # ranked = sorted(zip(candidate_titles, scores), key=lambda x: x[1], reverse=True)[:10]
    pairs = [(query, title) for title in candidate_titles]
    scores = model.predict(pairs)

    ranked = sorted(zip(candidate_titles, scores), key=lambda x: x[1], reverse=True)[:10]
    
        
    return ranked