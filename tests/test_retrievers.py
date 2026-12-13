import pytest

from conftest import embed_query
from hybrid_rag.config import FusionParams
from hybrid_rag.fusion import rrf
from hybrid_rag.python_backend import PythonHybridRetriever


@pytest.fixture
def py(tiny_corpus, tiny_embeddings):
    r = PythonHybridRetriever(tiny_corpus, tiny_embeddings, chroma_path=None, collection="tiny_test")
    r.build()
    return r


def test_python_channels(py, tiny_corpus):
    q = "How long must client money records be kept?"
    v = embed_query(tiny_corpus, q)
    assert py.lexical(q, 3)[0] == "p0"
    assert py.dense_exact(v, 1) == py.dense(v, 1)
    assert py.reference("What does COBS Rule 3.1.2 require?", v, 5)[:2] == ["p1", "p2"] or set(
        py.reference("What does COBS Rule 3.1.2 require?", v, 5)
    ) == {"p1", "p2"}
    assert py.reference("What does AML Rule 3.1.2 require?", v, 5) == []  # wrong document


def test_python_search_is_rrf_of_channels(py, tiny_corpus):
    q = "Who prepares the annual report under Rule 6.3.1?"
    v = embed_query(tiny_corpus, q)
    p = FusionParams(rrf_k=10, pool=6, weights={"lexical": 1, "dense": 0.5, "ref": 2})
    fused, _ = py.search(q, v, p, depth=6)
    ch = py.channels(q, v, 6).lists
    assert [x for x, _ in fused] == [x for x, _ in rrf(ch, p.weights, 10, 6)]
    assert fused[0][0] == "p5"


@pytest.mark.pg
def test_pg_matches_offline_fusion(pg_dsn, tiny_corpus, tiny_embeddings):
    from hybrid_rag.pg_backend import PgHybridRetriever

    pg = PgHybridRetriever(pg_dsn)
    pg.build(tiny_corpus, tiny_embeddings)
    q = "Who prepares the annual report under Rule 6.3.1?"
    v = embed_query(tiny_corpus, q)
    p = FusionParams(rrf_k=10, pool=6, weights={"lexical": 1, "dense": 0.5, "ref": 2})
    lists, _ = pg.channels(q, v, 6)
    fused, _ = pg.search(q, v, p, depth=6)
    assert [x for x, _ in fused] == [x for x, _ in rrf(lists, p.weights, 10, 6)]
    assert fused[0][0] == "p5"
    assert lists["ref"] == ["p5"]
    pg.close()
