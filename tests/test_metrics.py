import math
import random

import pytest

from hybrid_rag.fusion import rrf
from hybrid_rag.metrics import evaluate_run, per_query
from hybrid_rag.stats import bootstrap_ci, holm, paired_randomization


def test_hand_computed():
    m = per_query(["a", "x", "b", "y"], {"a", "b", "c"})
    assert m["recall@10"] == pytest.approx(2 / 3)
    assert m["map@10"] == pytest.approx((1 + 2 / 3) / 3)
    assert m["mrr@10"] == 1.0 and m["hit@1"] == 1.0
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg@10"] == pytest.approx((1 + 1 / math.log2(4)) / idcg)


def test_against_ranx():
    ranx = pytest.importorskip("ranx")
    rng = random.Random(1)
    docs = [f"d{i}" for i in range(60)]
    qrels, run = {}, {}
    for q in range(40):
        rel = rng.sample(docs, rng.randint(1, 5))
        ranked = rng.sample(docs, 30)
        qrels[f"q{q}"] = rel
        run[f"q{q}"] = ranked
    ours = evaluate_run(run, qrels)
    rq = ranx.Qrels({q: {d: 1 for d in rel} for q, rel in qrels.items()})
    rr = ranx.Run({q: {d: 100.0 - i for i, d in enumerate(r)} for q, r in run.items()})
    ref = ranx.evaluate(rq, rr, ["recall@10", "map@10", "ndcg@10", "mrr@10", "hit_rate@10", "recall@100"])
    mean = lambda m: sum(v[m] for v in ours.values()) / len(ours)
    assert mean("recall@10") == pytest.approx(ref["recall@10"])
    assert mean("map@10") == pytest.approx(ref["map@10"])
    assert mean("ndcg@10") == pytest.approx(ref["ndcg@10"])
    assert mean("mrr@10") == pytest.approx(ref["mrr@10"])
    assert mean("hit@10") == pytest.approx(ref["hit_rate@10"])
    assert mean("recall@100") == pytest.approx(ref["recall@100"])


def test_rrf_weights_and_ties():
    fused = rrf({"a": ["x", "y"], "b": ["y", "x"]}, {"a": 1, "b": 1}, k=60)
    assert [p for p, _ in fused] == ["x", "y"]  # equal scores -> id order
    fused = rrf({"a": ["x", "y"], "b": ["y", "x"]}, {"a": 1, "b": 2}, k=60)
    assert fused[0][0] == "y"
    assert rrf({"a": ["x"], "b": ["y"]}, {"a": 1, "b": 0}) == [("x", 1 / 61)]


def test_stats():
    lo, hi = bootstrap_ci([0.0, 1.0] * 50, 2000)
    assert lo < 0.5 < hi
    d, p = paired_randomization([1.0] * 30, [0.0] * 30, 2000)
    assert d == 1.0 and p < 0.01
    d, p = paired_randomization([0.3, 0.5], [0.3, 0.5], 2000)
    assert d == 0.0 and p == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
