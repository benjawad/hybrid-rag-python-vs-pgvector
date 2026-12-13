"""Backend 2: retrieval inside PostgreSQL (pgvector + full-text search).

The Python process keeps no index: one SQL round trip runs the three channels
(HNSW cosine search, tsvector full-text search, rule-reference match), fuses them
with weighted RRF and returns the top passages.

Lexical modes reproduce the two variants of the original project:
- ``and``: ``plainto_tsquery`` (every query term must match; "PostgreSQL v1")
- ``or`` : any analysed query term may match ("PostgreSQL v2")
"""

from __future__ import annotations

import io
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import DEFAULT_DSN, FusionParams, HnswParams
from .data import Corpus
from .text import doc_hints, query_refs

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS passages;
DROP TABLE IF EXISTS documents;
CREATE TABLE documents (
    doc_id INTEGER PRIMARY KEY,
    code   TEXT,
    title  TEXT NOT NULL
);
CREATE TABLE passages (
    id          TEXT PRIMARY KEY,
    doc_id      INTEGER NOT NULL REFERENCES documents(doc_id),
    passage_ref TEXT NOT NULL,
    ref_key     TEXT,
    ord         INTEGER NOT NULL,
    body        TEXT NOT NULL,
    index_text  TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('{regconfig}', index_text)) STORED,
    UNIQUE (doc_id, ord)
);
"""

INDEX_SQL = {
    "fts": "CREATE INDEX passages_tsv ON passages USING gin (tsv)",
    "ref": "CREATE INDEX passages_ref ON passages (ref_key)",
    "hnsw": (
        "CREATE INDEX passages_hnsw ON passages USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = {m}, ef_construction = {ef_construction})"
    ),
}

# Lexical query builders. In ``or`` mode PostgreSQL analyses the question with
# the same configuration as the documents and ORs the resulting lexemes
# (quoted, then parsed with the 'simple' config so they are not stemmed twice).
TSQUERY_SQL = {
    "and": "plainto_tsquery(%(cfg)s::regconfig, %(q)s)",
    "or": (
        "to_tsquery('simple', NULLIF(array_to_string(ARRAY("
        "SELECT '''' || replace(replace(lex, '\\', '\\\\'), '''', '''''') || '''' "
        "FROM unnest(tsvector_to_array(to_tsvector(%(cfg)s::regconfig, %(q)s))) lex"
        "), ' | '), ''))"
    ),
}

CHANNEL_SQL = """
WITH q AS (SELECT %(qvec)s::vector AS v, {tsquery} AS tsq),
dense AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM (
        -- The query vector is passed as a parameter, not read from the CTE:
        -- pgvector only uses the HNSW index for ORDER BY column <=> constant.
        SELECT p.id, p.embedding <=> %(qvec)s::vector AS d
        FROM passages p
        ORDER BY p.embedding <=> %(qvec)s::vector
        LIMIT %(pool)s) s
),
lexical AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY s DESC, id) AS r FROM (
        SELECT p.id, {rank_fn}(p.tsv, q.tsq, %(norm)s) AS s
        FROM passages p, q
        WHERE q.tsq IS NOT NULL AND p.tsv @@ q.tsq
        ORDER BY s DESC, p.id
        LIMIT %(pool)s) s
),
ref AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM (
        SELECT p.id, p.embedding <=> q.v AS d
        FROM passages p, q
        WHERE cardinality(%(refs)s::text[]) > 0
          AND p.ref_key = ANY(%(refs)s::text[])
          AND (cardinality(%(docs)s::int[]) = 0 OR p.doc_id = ANY(%(docs)s::int[]))
        ORDER BY d, p.id
        LIMIT %(pool)s) s
)
"""

HYBRID_SQL = CHANNEL_SQL + """
SELECT id, SUM(w / (%(rrf_k)s + r)) AS score FROM (
    SELECT id, r, %(w_dense)s::float8 AS w FROM dense
    UNION ALL SELECT id, r, %(w_lexical)s::float8 FROM lexical
    UNION ALL SELECT id, r, %(w_ref)s::float8 FROM ref
) u
WHERE w > 0
GROUP BY id
ORDER BY score DESC, id
LIMIT %(depth)s
"""

CHANNELS_ONLY_SQL = CHANNEL_SQL + """
SELECT 'dense' AS c, id, r FROM dense
UNION ALL SELECT 'lexical', id, r FROM lexical
UNION ALL SELECT 'ref', id, r FROM ref
ORDER BY 1, 3
"""


class PgHybridRetriever:
    def __init__(
        self,
        dsn: str = DEFAULT_DSN,
        lexical_mode: str = "or",
        regconfig: str = "english",
        rank_fn: str = "ts_rank_cd",
        rank_norm: int = 0,
        hnsw: HnswParams = HnswParams(),
        schema: str = "public",
    ):
        if lexical_mode not in TSQUERY_SQL:
            raise ValueError(f"lexical_mode must be one of {sorted(TSQUERY_SQL)}")
        if rank_fn not in ("ts_rank", "ts_rank_cd"):
            raise ValueError("rank_fn must be ts_rank or ts_rank_cd")
        self.dsn = dsn
        self.lexical_mode = lexical_mode
        self.regconfig = regconfig
        self.rank_fn = rank_fn
        self.rank_norm = rank_norm
        self.hnsw = hnsw
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # One schema per (dataset, encoder) so several benchmarks share a database.
        if not schema.replace("_", "").isalnum():
            raise ValueError(f"invalid schema name {schema!r}")
        self.schema = schema
        self.conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        self.conn.execute(f'SET search_path TO "{schema}", public')
        register_vector(self.conn)
        self.code_to_docs: dict[str, list[int]] = {}
        self._set_session()

    def _set_session(self) -> None:
        self.conn.execute(f"SET hnsw.ef_search = {int(self.hnsw.ef_search)}")

    def close(self) -> None:
        self.conn.close()

    # -- building ------------------------------------------------------------

    def build(self, corpus: Corpus, embeddings: np.ndarray) -> dict[str, float]:
        """Create the schema, bulk-load with COPY, build the indexes; returns timings (s)."""
        if self.regconfig not in ("english", "simple"):
            raise ValueError("regconfig must be 'english' or 'simple'")
        dim = embeddings.shape[1]
        out: dict[str, float] = {}
        t0 = time.perf_counter()
        with self.conn.transaction():
            self.conn.execute(SCHEMA_SQL.format(dim=int(dim), regconfig=self.regconfig))
            with self.conn.cursor().copy("COPY documents (doc_id, code, title) FROM STDIN") as cp:
                for d in corpus.documents.values():
                    cp.write_row((d.doc_id, d.code or None, d.title))
            with self.conn.cursor().copy(
                "COPY passages (id, doc_id, passage_ref, ref_key, ord, body, index_text, embedding) FROM STDIN"
            ) as cp:
                for p, e in zip(corpus.passages, embeddings):
                    cp.write_row((p.id, p.doc_id, p.ref, p.ref_key, p.ord, p.text, corpus.index_text(p), _vec_literal(e)))
        out["copy_s"] = time.perf_counter() - t0
        for name, sql in INDEX_SQL.items():
            t0 = time.perf_counter()
            self.conn.execute(sql.format(m=self.hnsw.m, ef_construction=self.hnsw.ef_construction))
            out[f"index_{name}_s"] = time.perf_counter() - t0
        self.conn.execute("ANALYZE documents, passages")
        out["table_size_mb"] = self._size("passages")
        out["hnsw_size_mb"] = self._size("passages_hnsw")
        out["gin_size_mb"] = self._size("passages_tsv")
        out["passages"] = len(corpus.passages)
        self.code_to_docs = corpus.code_to_docs()
        return out

    def attach(self, corpus: Corpus) -> None:
        """Use an already-loaded database (only document codes are needed client-side)."""
        self.code_to_docs = corpus.code_to_docs()

    def _size(self, rel: str) -> float:
        rel = f'"{self.schema}".{rel}'
        return float(self.conn.execute("SELECT pg_total_relation_size(%s::regclass) / 1048576.0", (rel,)).fetchone()[0])

    # -- search ------------------------------------------------------------------

    def _params(self, query: str, qvec: np.ndarray, pool: int) -> dict:
        return {
            "qvec": np.asarray(qvec, dtype=np.float32),
            "q": query,
            "cfg": self.regconfig,
            "norm": self.rank_norm,
            "pool": pool,
            "refs": query_refs(query),
            "docs": doc_hints(query, self.code_to_docs),
        }

    def _sql(self, template: str) -> str:
        return template.format(tsquery=TSQUERY_SQL[self.lexical_mode], rank_fn=self.rank_fn)

    def channels(self, query: str, qvec: np.ndarray, pool: int) -> tuple[dict[str, list[str]], float]:
        t0 = time.perf_counter()
        rows = self.conn.execute(self._sql(CHANNELS_ONLY_SQL), self._params(query, qvec, pool)).fetchall()
        ms = (time.perf_counter() - t0) * 1000
        lists: dict[str, list[str]] = {"dense": [], "lexical": [], "ref": []}
        for c, pid, _ in rows:
            lists[c].append(pid)
        return lists, ms

    def search(self, query: str, qvec: np.ndarray, params: FusionParams, depth: int = 10) -> tuple[list[tuple[str, float]], dict[str, float]]:
        p = self._params(query, qvec, params.pool)
        w = params.weights
        p.update(rrf_k=params.rrf_k, depth=depth, w_dense=w.get("dense", 0.0), w_lexical=w.get("lexical", 0.0), w_ref=w.get("ref", 0.0))
        t0 = time.perf_counter()
        rows = self.conn.execute(self._sql(HYBRID_SQL), p).fetchall()
        ms = (time.perf_counter() - t0) * 1000
        return [(r[0], float(r[1])) for r in rows], {"total_ms": ms}

    def dense_exact(self, qvec: np.ndarray, n: int) -> list[str]:
        """Exact cosine search (index disabled), to measure HNSW recall."""
        with self.conn.transaction():
            self.conn.execute("SET LOCAL enable_indexscan = off")
            rows = self.conn.execute(
                "SELECT id FROM passages ORDER BY embedding <=> %s::vector, id LIMIT %s",
                (np.asarray(qvec, dtype=np.float32), n),
            ).fetchall()
        return [r[0] for r in rows]

    def explain(self, query: str, qvec: np.ndarray, params: FusionParams, depth: int = 10) -> str:
        p = self._params(query, qvec, params.pool)
        w = params.weights
        p.update(rrf_k=params.rrf_k, depth=depth, w_dense=w.get("dense", 0.0), w_lexical=w.get("lexical", 0.0), w_ref=w.get("ref", 0.0))
        rows = self.conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + self._sql(HYBRID_SQL), p).fetchall()
        return "\n".join(r[0] for r in rows)

    def context(self, ids: list[str], window: int = 1, budget_words: int = 1500) -> list[dict]:
        """Hits plus their neighbours in the same document, in one query."""
        rows = self.conn.execute(
            """
            WITH hits AS (SELECT id, ordinality AS hit_rank FROM unnest(%(ids)s::text[]) WITH ORDINALITY id)
            SELECT n.id, n.doc_id, n.passage_ref, CASE WHEN n.id = h.id THEN NULL ELSE h.id END, n.body,
                   h.hit_rank, n.ord - p.ord AS off
            FROM hits h
            JOIN passages p ON p.id = h.id
            JOIN passages n ON n.doc_id = p.doc_id AND n.ord BETWEEN p.ord - %(w)s AND p.ord + %(w)s
            ORDER BY h.hit_rank, n.ord
            """,
            {"ids": ids, "w": window},
        ).fetchall()
        out, seen, used = [], set(), 0
        # Same order and budget rule as the Python backend: hit, then neighbours by offset.
        by_hit: dict[int, list] = {}
        for r in rows:
            by_hit.setdefault(r[5], []).append(r)
        for hit_rank in sorted(by_hit):
            for r in sorted(by_hit[hit_rank], key=lambda r: r[6]):
                pid = r[0]
                if pid in seen:
                    continue
                cost = len(r[4].split())
                if out and used + cost > budget_words:
                    continue
                seen.add(pid)
                used += cost
                out.append({"id": pid, "doc_id": r[1], "ref": r[2], "neighbour_of": r[3], "text": r[4]})
        return out


def _vec_literal(v: np.ndarray) -> str:
    buf = io.StringIO()
    buf.write("[")
    buf.write(",".join(f"{x:.9g}" for x in v))
    buf.write("]")
    return buf.getvalue()
