-- Reference copy of the schema and the hybrid query built by src/hybrid_rag/pg_backend.py
-- (dim = 384 for minilm-l6, 256 for wordllama-256; regconfig = english). `hrag build` creates it
-- for you, in a schema named after the dataset and encoder (for example clapnq_minilm_l6).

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
    embedding   vector(384) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', index_text)) STORED,
    UNIQUE (doc_id, ord)
);
CREATE INDEX passages_tsv ON passages USING gin (tsv);
CREATE INDEX passages_ref ON passages (ref_key);
CREATE INDEX passages_hnsw ON passages USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

SET hnsw.ef_search = 100;

-- Hybrid search, one round trip. Parameters: %(qvec)s %(q)s %(cfg)s %(norm)s %(pool)s %(refs)s %(docs)s
-- %(rrf_k)s %(w_dense)s %(w_lexical)s %(w_ref)s %(depth)s. Lexical mode 'or', ts_rank shown:
WITH q AS (SELECT %(qvec)s::vector AS v, to_tsquery('simple', NULLIF(array_to_string(ARRAY(SELECT '''' || replace(replace(lex, '\', '\\'), '''', '''''') || '''' FROM unnest(tsvector_to_array(to_tsvector(%(cfg)s::regconfig, %(q)s))) lex), ' | '), '')) AS tsq),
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
        SELECT p.id, ts_rank(p.tsv, q.tsq, %(norm)s) AS s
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

SELECT id, SUM(w / (%(rrf_k)s + r)) AS score FROM (
    SELECT id, r, %(w_dense)s::float8 AS w FROM dense
    UNION ALL SELECT id, r, %(w_lexical)s::float8 FROM lexical
    UNION ALL SELECT id, r, %(w_ref)s::float8 FROM ref
) u
WHERE w > 0
GROUP BY id
ORDER BY score DESC, id
LIMIT %(depth)s;
