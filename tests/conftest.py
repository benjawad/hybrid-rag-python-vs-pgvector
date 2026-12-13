import os

import numpy as np
import pytest

from hybrid_rag.data import Corpus, Document, Passage, Query
from hybrid_rag.text import passage_ref_key

TEXTS = [
    (1, "3.1.1", "A Relevant Person must keep records of client money for six years."),
    (1, "3.1.2", "Client money must be held in a segregated account with an eligible bank."),
    (1, "3.1.2.Guidance.1.", "Guidance on segregation: the account name must show it holds client money."),
    (2, "6.2.1", "An Authorised Person must report suspicious transactions to the FIU."),
    (2, "6.2.2", "Training on anti money laundering must be given to all relevant employees."),
    (2, "6.3.1", "The MLRO must prepare an annual report for the governing body."),
]


@pytest.fixture
def tiny_corpus() -> Corpus:
    docs = {1: Document(1, "COBS", "Conduct of Business"), 2: Document(2, "AML", "Anti Money Laundering")}
    passages = [
        Passage(id=f"p{i}", doc_id=d, ref=r, ref_key=passage_ref_key(r), ord=i, text=t)
        for i, (d, r, t) in enumerate(TEXTS)
    ]
    return Corpus(docs, passages)


@pytest.fixture
def tiny_embeddings(tiny_corpus) -> np.ndarray:
    # Bag-of-words vectors on a fixed vocabulary: deterministic, no model download.
    vocab = sorted({w for p in tiny_corpus.passages for w in p.text.lower().split()})
    m = np.array([[p.text.lower().split().count(w) for w in vocab] for p in tiny_corpus.passages], dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    tiny_corpus._vocab = vocab
    return m


def embed_query(corpus, text: str) -> np.ndarray:
    v = np.array([text.lower().split().count(w) for w in corpus._vocab], dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n else v + 1e-6


@pytest.fixture
def pg_dsn():
    dsn = os.environ.get("RAG_TEST_DSN")
    if not dsn:
        pytest.skip("set RAG_TEST_DSN to run PostgreSQL tests")
    return dsn
