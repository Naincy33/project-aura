import math


def evaluate_retrieval(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5):
    """
    Evaluate one retrieval query against manually labelled relevant chunk IDs.
    Metrics are meaningful only when relevant_ids are human-labelled.
    """
    relevant = set(relevant_ids)
    ranked = retrieved_ids[:k]

    if not relevant:
        raise ValueError("At least one relevant chunk ID is required.")

    hits = [index for index, chunk_id in enumerate(ranked) if chunk_id in relevant]
    hit_count = len(hits)

    precision = hit_count / k if k else 0.0
    recall = hit_count / len(relevant)
    reciprocal_rank = 1.0 / (hits[0] + 1) if hits else 0.0

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, chunk_id in enumerate(ranked)
        if chunk_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0

    return {
        f"precision_at_{k}": round(precision, 4),
        f"recall_at_{k}": round(recall, 4),
        "mrr": round(reciprocal_rank, 4),
        f"ndcg_at_{k}": round(ndcg, 4),
        "relevant_hits": hit_count,
        "retrieved": len(ranked),
    }


def aggregate_metrics(rows: list[dict]):
    if not rows:
        return {}

    metric_keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float))
    ]
    return {
        key: round(sum(row[key] for row in rows) / len(rows), 4)
        for key in metric_keys
    }
