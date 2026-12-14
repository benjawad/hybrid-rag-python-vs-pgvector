# Hybrid RAG retrieval: Python stack vs PostgreSQL

Hybrid retrieval for RAG combines keyword search and vector search, plus exact rule-number lookup
where the data has rule numbers, and fuses the result lists with Reciprocal Rank Fusion. This
repository implements it twice, on the same data, with the same embeddings and the same fusion:

- **Python stack**: Chroma (HNSW) + `rank_bm25` + fusion in Python;
- **PostgreSQL**: pgvector (HNSW) + full-text search + fusion, in one SQL statement.

The question is whether a RAG system can drop the separate vector store and keyword index and
keep everything in PostgreSQL. Measured on two public benchmarks, the answer is yes: **the same
quality on real user questions, 3.5 times less latency on a large corpus, and one place for all
the data**. On one benchmark, PostgreSQL's keyword ranking costs about 3 points of recall; that
case is described below with the others.

## Why PostgreSQL

| | Python stack | PostgreSQL | Benchmark |
|---|---|---|---|
| Hybrid search, 178,890 passages, P50 / P95 | 248 / 475 ms | **71 / 178 ms** (OR), **3 / 5 ms** (AND) | CLAPnq |
| Hybrid search, 13,012 passages, P50 / P95 | 31 / 64 ms | 30 / 48 ms | ObliQA |
| Recall@10 on real Google queries (1,454) | 77.0 | 76.6 (OR), 77.1 (AND) | CLAPnq |
| Recall@10 on generated questions (2,786) | **77.6** | 74.7 | ObliQA |
| Where the data lives | Chroma store + BM25 index in RAM + passage files | one table | |
| Startup on 178,890 passages | 18 s (BM25 rebuilt in RAM) | 33 ms (open a connection) | CLAPnq |
| Same top 10 as the offline evaluation | 500 / 500 | 500 / 500 | both |

Recall@10 in %, encoder all-MiniLM-L6-v2, fusion tuned on a separate split. Latency of one hybrid
search on 4 vCPU, query encoding excluded (3 to 5 ms more, the same for both).

### 1. Time: PostgreSQL scales, the Python keyword index does not

The vector search costs about 3 ms in both engines, on 13k as on 179k passages: HNSW scales well
in Chroma and in pgvector alike. The difference is the keyword channel.

- `rank_bm25` scores every passage in Python for every query, so its cost grows with the corpus:
  28 ms on 13,012 passages, 245 ms on 178,890.
- PostgreSQL reads only the passages that contain a query word, through a GIN index. The hybrid
  OR query stays at 71 ms on 178,890 passages.
- With AND matching (every query word must appear), the keyword channel reads very few passages
  and the whole hybrid query takes 3 ms on both corpora.

Index build on 178,890 passages: 70 s in PostgreSQL (bulk `COPY` 32 s, HNSW 31 s, full-text 7 s)
against 89 s in Python (Chroma 72 s, BM25 17 s). The Python BM25 index lives only in RAM and is
rebuilt at every start (18 s); PostgreSQL's indexes are on disk and ready when the server is.

Details: `results/clapnq/minilm-l6/systems.json` and `results/obliqa/minilm-l6/systems.json`.

### 2. Quality: equal on real user questions

| System | CLAPnq, real Google queries (1,454) | ObliQA, generated questions (2,786) |
|---|---|---|
| Content words in question / shared with the answer | 4.5 / 3.1 | 14.8 / 8.7 |
| BM25 (Python) | 57.8 [55.3, 60.4] | **76.7** [75.3, 78.1] |
| Full-text search, OR + `ts_rank` (PostgreSQL) | 46.6 [44.1, 49.2] | 71.7 [70.2, 73.2] |
| Full-text search, AND (PostgreSQL) | 16.9 [15.0, 18.9] | 0.3 [0.1, 0.5] |
| Dense, exact | **77.9** [75.7, 79.9] | 62.3 [60.6, 63.9] |
| **Hybrid, Python** (tuned) | **77.0** [74.8, 79.1] | **77.6** [76.2, 78.9] |
| **Hybrid, PostgreSQL OR** (tuned) | **76.6** [74.5, 78.7] | 74.7 [73.3, 76.2] |
| Hybrid, PostgreSQL AND (tuned) | 77.1 [75.0, 79.2] | 57.3 [55.6, 59.0] |

Recall@10 in % with 95% bootstrap intervals. CLAPnq column: the 1,454 train questions not used
for tuning; the official dev split (300 questions) gives hybrid Python 77.7 and hybrid
PostgreSQL OR 78.7. Published references: Recall@10 of 67 for BM25 and 79 for all-MiniLM-L6-v2
on CLAPnq dev (Rosenthal et al.), 76.1 for BM25 on ObliQA test (Gokhan et al.).

- **On real user questions, PostgreSQL loses nothing.** Hybrid Python 77.0, hybrid PostgreSQL
  76.6: the difference is not significant (p = 1.0, paired randomization test, Holm correction).
  Real queries are short and share few words with their answer, so the vector channel carries
  the result and the weaker keyword ranking of PostgreSQL does not matter.
- **Both backends find the same passages.** Given the same channel lists, the running Python and
  PostgreSQL services return exactly the top 10 used for scoring, on 500 of 500 questions for
  each benchmark. HNSW recall against exact search on CLAPnq is 98.5% for pgvector and 98.3% for
  Chroma.
- **Hybrid is the safe default in both engines.** Which channel wins depends on the questions:
  vector search wins by 20 points on CLAPnq, BM25 wins by 14 points on ObliQA. No single channel
  is safe on both; the hybrid stays within 1 point of the better channel in Python, and within
  1.3 (CLAPnq) and 2.0 (ObliQA) points in PostgreSQL.

### 3. One source of truth

| | Python stack | PostgreSQL |
|---|---|---|
| Passage text, document, rule number | dataset files loaded by Python | `passages` table |
| Embeddings | Chroma store (its own SQLite and HNSW files) | `embedding vector(384)` column, HNSW index |
| Keyword index | `rank_bm25` object in process RAM | `tsvector` column generated from the text, GIN index |
| Rule-number lookup | Python dictionary | B-tree index on `ref_key` |
| Fusion | Python code | the same SQL statement as the search |
| Adding or editing a passage | write to Chroma, then rebuild the whole BM25 index (`rank_bm25` has no incremental update) | one `INSERT` or `UPDATE`; the database recomputes the keyword vector and updates every index in the same transaction |
| Restart | reopen Chroma, re-read the texts, rebuild BM25 (18 s, 344 MB on 178,890 passages) | nothing to rebuild |
| Backup, access rights, monitoring | three stores to handle | the tools already used for the database |

In the Python stack the same passage exists three times, in three formats, and nothing keeps the
copies in step: a passage added to Chroma is invisible to keyword search until BM25 is rebuilt.
In PostgreSQL the keyword vector is a generated column (`GENERATED ALWAYS AS (to_tsvector(...))
STORED`), so it cannot disagree with the text, and a transaction that changes a passage changes
its text, its embedding and both indexes together, or none of them. Each search runs as one
statement on one consistent snapshot of the data, even while documents are being updated.

The whole hybrid search is one SQL statement (`sql/schema.sql`): the client sends the question
and its vector and gets back the fused top 10. Filters on documents or metadata can be added as
ordinary `WHERE` clauses.

## Where PostgreSQL loses

These results are part of the evaluation and are reported in full in the per-run reports.

1. **Keyword-heavy questions: about 3 points of recall.** On ObliQA, where questions are written
   from the passages and reuse their exact terms, hybrid PostgreSQL is 2.8 Recall@10 points
   behind hybrid Python (74.7 against 77.6, p = 0.002), and 2.6 points behind with the WordLlama
   encoder. The cause is the ranking function: `ts_rank` counts how often query words appear but
   has no inverse document frequency, so it is not BM25. On its own, PostgreSQL full-text search
   is 5 points behind BM25 on ObliQA and 11 points behind on CLAPnq; fusion with the vector
   channel hides that gap on CLAPnq, not on ObliQA. A BM25 ranking inside PostgreSQL (an
   extension such as ParadeDB's `pg_search` or VectorChord-BM25) would target this gap; it was not
   tested here.
2. **AND matching fails on long questions.** `plainto_tsquery` requires every word of the question
   in the passage. Short queries often satisfy that, so on CLAPnq hybrid with AND is as good as
   with OR (77.1) and runs in 3 ms. Long questions almost never do: on ObliQA, AND alone has a
   Recall@10 of 0.3 and drags the hybrid down to 57.3, 17 points below OR. Use OR for
   natural-language questions, or choose by question length.
3. **The ranking function matters a lot.** On the ObliQA tuning split, `ts_rank_cd` without length
   normalization scores 1.4 Recall@10 (it rewards long passages), against 72.8 for `ts_rank` with
   logarithmic length normalization, the variant used here.
4. **pgvector only uses its HNSW index if the query vector is a literal parameter of the
   `ORDER BY`.** Reading it from a CTE silently turns the search into a sequential scan. Checked
   with `EXPLAIN ANALYZE` (`results/<dataset>/<encoder>/explain_hybrid_or.txt`).
5. **Storage.** On 178,890 passages the table takes 1,083 MB on disk, plus 349 MB for HNSW and
   47 MB for the full-text index. The Python process holds about 344 MB after startup, plus the
   Chroma files.

## Benchmarks

- **CLAPnq** (Apache-2.0): real Google search queries from Natural Questions, 178,890 Wikipedia
  passages, one relevant passage per question. Tuning on 500 train questions, report on the
  official dev split (300) and the other 1,454 train questions.
- **ObliQA**: 27,869 questions generated by GPT-4 from 13,012 passages of financial regulation
  (ADGM). Tuning on dev (2,788), report on test (2,786).

Running both matters: a benchmark of generated questions makes keyword search look stronger than
it is on real queries. Fusion settings are tuned on a separate split of each benchmark; scores
come with 95% bootstrap intervals and paired randomization tests with Holm correction.

Summary across both encoders: [`results/SUMMARY.md`](results/SUMMARY.md). Full tables (all
systems, ablations, paired tests, breakdowns by word overlap, build cost, HNSW recall, cold
start, query plans): `results/<dataset>/<encoder>/REPORT.md`. Method:
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Reproduce

Requirements: Python ≥ 3.11, Docker (or a PostgreSQL 16 with pgvector ≥ 0.6), about 4 GB of RAM
for CLAPnq.

```bash
docker compose up -d                 # PostgreSQL 16 + pgvector 0.6.0
pip install -e ".[dev]"
hrag prepare                         # download CLAPnq at a pinned commit, encode passages and questions
hrag build                           # Chroma + BM25, PostgreSQL tables and indexes
hrag channels                        # every retrieval channel on every split
hrag tune                            # choose fusion settings on the tuning split
hrag evaluate                        # score every system on the report splits
hrag systems                         # latency, top-10 parity, HNSW recall, cold start
hrag report                          # results/clapnq/minilm-l6/REPORT.md
hrag summary                         # results/SUMMARY.md, every dataset and encoder
pytest -q                            # unit tests (PostgreSQL tests need RAG_TEST_DSN)
```

Every command takes `--dataset clapnq|obliqa` (default `clapnq`) and
`--encoder minilm-l6|wordllama-256` (default `minilm-l6`). Encoding the 178,890 CLAPnq passages
with MiniLM takes about an hour on 4 vCPU without a GPU; the other steps take minutes.
`--encoder e5-base` (or `e5-small`, `bge-m3`, `bge-base-en`) reruns everything with a
sentence-transformers model after `pip install -e ".[st]"`.

## Layout

```
src/hybrid_rag/
  datasets.py        the two benchmarks: splits, loaders, published scores
  clapnq.py          CLAPnq download (pinned commit) and loading
  data.py            ObliQA download (pinned commit), corpus and relevance judgments
  text.py            analyzer aligned with PostgreSQL 'english', rule-number extraction
  encoders.py        MiniLM (ONNX), WordLlama and sentence-transformers encoders, cached embeddings
  python_backend.py  Chroma + BM25 + rule lookup
  pg_backend.py      schema, indexes, one-statement hybrid SQL
  fusion.py          weighted RRF shared by both backends
  metrics.py stats.py  trec_eval-style metrics, bootstrap, randomization test, Holm
  experiments.py     channels, tuning, evaluation, latency
sql/schema.sql       the schema and hybrid query, for reading
configs/             fusion settings chosen on each tuning split
results/             metrics, per-question scores, top-10 runs (TREC format), query plans
docs/                METHODOLOGY.md, DATA.md
```

## Limits

- **Encoders.** The machine used for these runs could not download models from the Hugging Face
  hub. all-MiniLM-L6-v2 was available through Chroma's own copy; stronger encoders (e5, BGE)
  could not be tested. The CLAPnq authors report 85 to 87 Recall@10 for BGE-base and E5-base-v2
  on dev, against 79 for MiniLM. The backend comparison does not depend on the encoder, because
  both backends get identical vectors.
- **No reranker**, for the same reason.
- **Relevance judgments.** CLAPnq marks one passage per question, so another passage that also
  answers counts as a miss. ObliQA questions were generated by GPT-4 and experts judged about 13%
  of the linked passages not fully relevant.
- **English only**: the cross-lingual part of the original study cannot be reproduced on this data.
- **Latency**: one client, PostgreSQL on the same 4 vCPU machine; not a load test. Concurrent
  queries, writes during search and a remote database were not measured.
- **Consistency and operations.** The single-source-of-truth points above follow from how
  PostgreSQL works (generated columns, transactions, one storage engine); they were not
  benchmarked.

## Data and licence

The code is under the MIT licence. The datasets are not included: `hrag prepare` downloads them
from their authors' repositories at pinned commits (see [`docs/DATA.md`](docs/DATA.md) for
sources, licences and citations).

Rosenthal, S., Sil, A., Florian, R., Roukos, S. (2024). *CLAPNQ: Cohesive Long-form Answers from
Passages in Natural Questions for RAG systems*. arXiv:2404.02103.

Gokhan, T., Wang, K., Gurevych, I., Briscoe, T. (2024). *RIRAG: Regulatory Information Retrieval
and Answer Generation*. arXiv:2409.05677.
