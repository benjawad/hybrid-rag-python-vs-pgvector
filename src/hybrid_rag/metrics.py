"""Ranking metrics with binary relevance and several relevant passages per query.

Definitions follow trec_eval (checked against ``ranx`` in tests/test_metrics.py):

- Recall@k  = |relevant in top k| / |relevant|   (main metric of the RIRAG paper)
- MAP@k     = sum over relevant hits in top k of precision@rank, divided by |relevant|
- nDCG@k    = DCG@k / ideal DCG@k with gains 1 and log2(rank + 1) discount
- MRR@k     = 1 / rank of the first relevant passage (0 if none in top k)
- Hit@k     = 1 if at least one relevant passage is in the top k
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

METRICS = ("recall@10", "map@10", "ndcg@10", "mrr@10", "hit@1", "hit@10", "recall@100")


def per_query(ranked: Sequence[str], relevant: Iterable[str]) -> dict[str, float]:
    rel = set(relevant)
    n_rel = len(rel)
    if n_rel == 0:
        raise ValueError("query without relevant passages")
    hits = [pid in rel for pid in ranked]

    def recall(k: int) -> float:
        return sum(hits[:k]) / n_rel

    ap10, found = 0.0, 0
    for i, h in enumerate(hits[:10], start=1):
        if h:
            found += 1
            ap10 += found / i
    dcg = sum(1.0 / math.log2(i + 1) for i, h in enumerate(hits[:10], start=1) if h)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_rel, 10) + 1))
    first = next((i for i, h in enumerate(hits[:10], start=1) if h), None)
    return {
        "recall@10": recall(10),
        "map@10": ap10 / n_rel,
        "ndcg@10": dcg / idcg,
        "mrr@10": 1.0 / first if first else 0.0,
        "hit@1": 1.0 if hits[:1] == [True] else 0.0,
        "hit@10": 1.0 if any(hits[:10]) else 0.0,
        "recall@100": recall(100),
    }


def evaluate_run(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Iterable[str]]
) -> dict[str, dict[str, float]]:
    """Per-query metrics for every query in ``qrels`` (a missing run entry scores 0)."""
    return {qid: per_query(run.get(qid, []), rel) for qid, rel in qrels.items()}


def mean(per_q: Mapping[str, Mapping[str, float]], metric: str) -> float:
    vals = [m[metric] for m in per_q.values()]
    return sum(vals) / len(vals)
