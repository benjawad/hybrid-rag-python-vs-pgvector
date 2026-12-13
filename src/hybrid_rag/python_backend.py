"""Backend 1: everything in the Python process.

- lexical : BM25 (rank_bm25, Okapi k1=1.5 b=0.75) over the English analyzer
- dense   : Chroma HNSW (cosine), or exact NumPy search for reference
- ref     : passages whose rule number is cited in the question, ranked by
            dense similarity (restricted to the documents named in the question)
- fusion  : weighted RRF (fusion.rrf)
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
from rank_bm25 import BM25Okapi

from .config import DATA_DIR, FusionParams, HnswParams
from .data import Corpus
from .fusion import rrf
from .text import analyze, doc_hints, query_refs

CHANNELS = ("lexical", "dense", "ref")


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


@dataclass
class ChannelResult:
    lists: dict[str, list[str]]
    timings_ms: dict[str, float]


class PythonHybridRetriever:
    def __init__(
        self,
        corpus: Corpus,
        embeddings: np.ndarray,
        analyzer: str = "english",
        hnsw: HnswParams = HnswParams(),
        chroma_path: Path | None = DATA_DIR / "chroma",
        collection: str = "obliqa_passages",
    ):
        if len(corpus.passages) != len(embeddings):
            raise ValueError("one embedding per passage expected")
        self.corpus = corpus
        self.emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.analyzer = analyzer
        self.hnsw = hnsw
        self.chroma_path = chroma_path
        self.collection_name = collection
        self.ids = [p.id for p in corpus.passages]
        self.code_to_docs = corpus.code_to_docs()
        self.bm25: BM25Okapi | None = None
        self.collection = None
        self.by_ref: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(corpus.passages):
            if p.ref_key:
                self.by_ref[p.ref_key].append(i)
        self.doc_of = np.array([p.doc_id for p in corpus.passages])
        self._pos = {(p.doc_id, p.ord): i for i, p in enumerate(corpus.passages)}

    # -- building ------------------------------------------------------------

    def _client(self):
        import chromadb

        if self.chroma_path is None:
            return chromadb.EphemeralClient()
        return chromadb.PersistentClient(path=str(self.chroma_path))

    def build(self, reset: bool = True, batch_size: int = 2000) -> dict[str, float]:
        """Build both indexes; returns timings (s) and memory deltas (MB)."""
        ram0 = rss_mb()
        t0 = time.perf_counter()
        client = self._client()
        if reset:
            try:
                client.delete_collection(self.collection_name)
            except Exception:  # collection absent
                pass
        self.collection = client.get_or_create_collection(
            self.collection_name,
            embedding_function=None,
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "max_neighbors": self.hnsw.m,
                    "ef_construction": self.hnsw.ef_construction,
                    "ef_search": self.hnsw.ef_search,
                }
            },
        )
        if reset or self.collection.count() == 0:
            for s in range(0, len(self.ids), batch_size):
                self.collection.add(
                    ids=self.ids[s : s + batch_size],
                    embeddings=self.emb[s : s + batch_size],
                    metadatas=[{"doc_id": int(d)} for d in self.doc_of[s : s + batch_size]],
                )
        chroma_s = time.perf_counter() - t0
        ram1 = rss_mb()
        bm25_s = self.build_bm25()
        return {
            "chroma_ingest_s": chroma_s,
            "bm25_build_s": bm25_s,
            "chroma_ram_mb": ram1 - ram0,
            "bm25_ram_mb": rss_mb() - ram1,
            "passages": len(self.ids),
        }

    def build_bm25(self) -> float:
        t0 = time.perf_counter()
        tokenized = [analyze(self.corpus.index_text(p), self.analyzer) for p in self.corpus.passages]
        self.bm25 = BM25Okapi(tokenized)
        return time.perf_counter() - t0

    def open(self) -> dict[str, float]:
        """Cold start from an existing Chroma store: reopen it and rebuild BM25 in RAM."""
        t0 = time.perf_counter()
        self.collection = self._client().get_collection(self.collection_name)
        open_s = time.perf_counter() - t0
        return {"chroma_open_s": open_s, "bm25_build_s": self.build_bm25()}

    # -- channels --------------------------------------------------------------

    def lexical(self, query: str, n: int) -> list[str]:
        assert self.bm25 is not None, "call build() or open() first"
        scores = self.bm25.get_scores(analyze(query, self.analyzer))
        n = min(n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = [i for i in top if scores[i] > 0.0]
        top.sort(key=lambda i: (-scores[i], self.ids[i]))
        return [self.ids[i] for i in top]

    def dense(self, qvec: np.ndarray, n: int) -> list[str]:
        res = self.collection.query(query_embeddings=[qvec], n_results=n, include=["distances"])
        return list(res["ids"][0])

    def dense_exact(self, qvec: np.ndarray, n: int) -> list[str]:
        sims = self.emb @ qvec
        n = min(n, len(sims))
        top = np.argpartition(-sims, n - 1)[:n]
        top = sorted(top, key=lambda i: (-sims[i], self.ids[i]))
        return [self.ids[i] for i in top]

    def reference(self, query: str, qvec: np.ndarray, n: int) -> list[str]:
        refs = query_refs(query)
        if not refs:
            return []
        cand = sorted({i for r in refs for i in self.by_ref.get(r, [])})
        docs = doc_hints(query, self.code_to_docs)
        if docs:
            cand = [i for i in cand if self.doc_of[i] in docs]
        if not cand:
            return []
        sims = self.emb[cand] @ qvec
        order = sorted(range(len(cand)), key=lambda j: (-sims[j], self.ids[cand[j]]))
        return [self.ids[cand[j]] for j in order[:n]]

    def channels(self, query: str, qvec: np.ndarray, pool: int, exact_dense: bool = False) -> ChannelResult:
        t = {}
        t0 = time.perf_counter()
        lex = self.lexical(query, pool)
        t["lexical_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        den = self.dense_exact(qvec, pool) if exact_dense else self.dense(qvec, pool)
        t["dense_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ref = self.reference(query, qvec, pool)
        t["ref_ms"] = (time.perf_counter() - t0) * 1000
        return ChannelResult({"lexical": lex, "dense": den, "ref": ref}, t)

    def search(self, query: str, qvec: np.ndarray, params: FusionParams, depth: int = 10) -> tuple[list[tuple[str, float]], dict[str, float]]:
        t0 = time.perf_counter()
        ch = self.channels(query, qvec, params.pool)
        t1 = time.perf_counter()
        fused = rrf(ch.lists, params.weights, params.rrf_k, depth)
        timings = {**ch.timings_ms, "fusion_ms": (time.perf_counter() - t1) * 1000}
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return fused, timings

    # -- context window ----------------------------------------------------------

    def context(self, ids: list[str], window: int = 1, budget_words: int = 1500) -> list[dict]:
        """Hits plus their neighbours in the same document, within a word budget."""
        out, seen, used = [], set(), 0
        for pid in ids:
            p = self.corpus.by_id[pid]
            for off in range(-window, window + 1):
                j = self._pos.get((p.doc_id, p.ord + off))
                if j is None or self.ids[j] in seen:
                    continue
                q = self.corpus.passages[j]
                cost = len(q.text.split())
                if out and used + cost > budget_words:
                    continue
                seen.add(q.id)
                used += cost
                out.append({"id": q.id, "doc_id": q.doc_id, "ref": q.ref, "neighbour_of": None if off == 0 else pid, "text": q.text})
        return out
