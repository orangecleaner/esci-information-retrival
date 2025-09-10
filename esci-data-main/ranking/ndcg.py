import math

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