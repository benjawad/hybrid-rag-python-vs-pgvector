# Methodology

## Question

For hybrid retrieval in a RAG pipeline (keyword search + vector search + exact rule-number
lookup, fused by Reciprocal Rank Fusion), what do we gain or lose by running everything inside
PostgreSQL (pgvector + full-text search, one SQL query) instead of a Python stack
(Chroma + rank_bm25 + fusion in Python)? Quality is measured on two public benchmarks, each with about a hundred times more questions
than the original 18-question private test set: ObliQA (synthetic questions on financial
regulation) and CLAPnq (real Google search queries on Wikipedia). See `docs/DATA.md`.

Running both matters. On ObliQA the questions were generated from the passages and reuse their
wording (about 9 shared content words per question), so plain BM25 is already very strong and
the dense channel adds little. CLAPnq questions are short real queries that share about 3
content words with their answer, which is the situation where vector search is supposed to
help. Each run reports the number and share of question words (stemmed, stop words removed)
found in the relevant passages, and Recall@10 by thirds of that share.

## Systems

Both backends index the same passages (13,012 for ObliQA, 178,890 for CLAPnq) and the same
embeddings.

| Channel | Python backend | PostgreSQL backend |
|---|---|---|
| Lexical | `rank_bm25` Okapi BM25 (k1 = 1.5, b = 0.75) over a Python analyzer built to match PostgreSQL's `english` configuration (same stop words, Snowball stemmer, dotted numbers kept whole; checked in `tests/test_text.py`) | `tsvector` + GIN index, `ts_rank_cd` or `ts_rank`; query terms joined with AND (`plainto_tsquery`) or OR |
| Dense | Chroma HNSW, cosine | pgvector HNSW, cosine |
| Rule reference | rule numbers cited in the question (`Rule 3.3.7A`) matched against passage numbers, restricted to the document whose code is cited (`COBS`), ranked by vector similarity | same logic in SQL (B-tree index on `ref_key`) |
| Fusion | weighted RRF in Python | weighted RRF in the same SQL statement |

HNSW uses the same parameters in both engines: m = 16, ef_construction = 64, ef_search = 100.

The rule-reference channel replaces the ISO-standard code matching of the original private
pipeline: ADGM questions cite rule numbers the way NDT questions cite ISO standards. CLAPnq has
no such numbers, so on CLAPnq the hybrid has two channels (lexical and dense).

## Embeddings

The machine that produced the published numbers could not reach the Hugging Face hub. Two
encoders were available without it:

- **all-MiniLM-L6-v2** (`--encoder minilm-l6`, the default): a 6-layer sentence-transformer,
  384 dimensions, run with ONNX Runtime from the copy that Chroma downloads and checks itself.
  Inputs are cut at 256 tokens, as in sentence-transformers. It is the dense baseline in the
  CLAPnq paper, so our dense scores can be checked against the published ones.
- **WordLlama** (`--encoder wordllama-256`, `l2_supercat`, 256 dimensions): a static
  token-embedding model whose weights ship in its PyPI wheel. Much weaker; kept to show how much
  the encoder matters.

Neither is a strong modern encoder. The backend comparison does not depend on the encoder,
because both backends receive identical vectors. `--encoder e5-base`, `e5-small`, `bge-m3` or
`bge-base-en` reruns everything with a sentence-transformers model
(`pip install -e ".[st]"`, network access to Hugging Face needed).

## Protocol

Each dataset has a tuning split and one or more report splits (ObliQA: dev / test; CLAPnq:
500 train questions / official dev and the other 1,454 train questions).

1. Every channel returns its top 100 passages for every question (`hrag channels`); runs are
   cached.
2. Fusion settings are chosen on the **tuning split** only (`hrag tune`): RRF k ∈ {10, 30, 60,
   100}, candidate pool ∈ {50, 100}, dense weight ∈ {0.25, 0.5, 1, 2, 4}, reference weight ∈
   {0, 0.5, 1, 2} (ObliQA only), lexical weight 1; criterion Recall@10, ties by nDCG@10. The
   PostgreSQL lexical variant is chosen there as well. The result is frozen in
   `configs/fusion-<dataset>-<encoder>.json`.
3. All systems are scored once on each **report split** (`hrag evaluate`).
4. `hrag systems` runs 500 random report questions end to end through each real backend
   (after 50 warm-up questions) and checks that each returns the same top 10 as the offline
   fusion used in step 3; it also measures latency, HNSW recall against exact search and
   cold start, and saves an `EXPLAIN ANALYZE` plan.

## Metrics and statistics

Recall@10 is the main metric (as in the RIRAG paper); MAP@10, nDCG@10, MRR@10, Hit@1, Hit@10
and Recall@100 are also reported. Definitions follow trec_eval and are tested against `ranx`.
95% intervals: percentile bootstrap over questions (10,000 resamples). Paired comparisons:
two-sided randomization test (10,000 sign flips), Holm correction across all reported
comparisons.

## Limits

- ObliQA questions are synthetic (GPT-4) and about 13% of the linked passages were judged not
  fully relevant by experts; absolute scores are noisy, differences between systems are more
  reliable.
- CLAPnq links each question to a single passage, so a passage from the same page that also
  answers it counts as a miss; absolute recall is a lower bound.
- English only: the cross-lingual (French question, English standard) part of the original
  study cannot be reproduced on this dataset.
- No cross-encoder reranker and no large encoder (same download restriction as above).
- `ts_rank_cd` and `ts_rank` are not BM25: they ignore document frequency. The lexical gap
  between the backends is partly this, partly the analyzer (PostgreSQL keeps tokens like
  `aml/cft` or e-mail addresses whole).
- Latency was measured with one client on a 4 vCPU cloud container, PostgreSQL on the same
  machine; it is not a load test.
