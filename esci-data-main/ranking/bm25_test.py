from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from tqdm import tqdm  
import time

es = Elasticsearch("http://localhost:9200")

def search_products(es, query: str, top_k):
    res = es.search(
        index="products",
        query={
            "match": {
                "title": query
            }
        },
        size=top_k
    )
    results_list = [
            {
                "doc_id": hit["_id"],
                "title": hit["_source"]["title"],
                "score": hit["_score"]
            }
            for hit in res["hits"]["hits"]
        ]
        
    return {
        "query": query,
        "results": results_list
    }

def ensure_documents_ready(es, expected_count, max_wait=10):
    """快速检查文档是否就绪，最多等待10秒"""
    for _ in range(max_wait):
        try:
            count = es.count(index="products")["count"]
            if count >= expected_count:
                return True
        except:
            pass
        time.sleep(1)
    return False

def bm25(features_product, features_query, top_k):
    if es.indices.exists(index="products"):
        es.indices.delete(index="products")

    # 优化索引设置 - 加快索引速度
    es.indices.create(
        index="products",
        mappings={
            "properties": {
                "title": {"type": "text"}
            }
        },
        settings={
            "refresh_interval": "5s",  # 5秒自动刷新（而不是默认1秒）
            "number_of_replicas": 0     # 无副本，加快索引速度
        }
    )

    batch_size = 2000  # 增大批次大小，减少网络往返
    total = len(features_product)

    for start in tqdm(range(0, total, batch_size)):
        end = min(start + batch_size, total)
        batch = features_product[start:end]

        actions = [
            {
                "_index": "products",
                "_id": f"prod_{start+i}",
                "_source": {"title": title}
            }
            for i, title in enumerate(batch)
        ]
        # 批量操作不刷新，最后统一刷新
        bulk(es, actions, refresh=False)

    # 只在最后强制刷新一次
    es.indices.refresh(index="products")
    
    # 快速验证文档就绪，最多等待10秒
    if not ensure_documents_ready(es, total):
        print(f"警告: 部分文档可能未就绪，继续执行搜索")
    
    result = []
    for query in features_query:
        result.append(search_products(es, query, top_k))

    return result