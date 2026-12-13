# CLAPnq: natural Google search questions (Natural Questions) over Wikipedia passages — encoder `wordllama-256`

## Retrieval quality, split `dev` (300 questions)

Questions have 4.4 content words on average, 3.0 of which appear in the relevant passage (share: mean 0.69, median 0.75; 18.3% of questions have every content word in it).

| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |
|---|---|---|---|---|---|---|
| BM25 (Python) | 62.3 [56.7, 67.7] | 39.6 [35.4, 43.9] | 32.6 | 32.6 | 20.7 | 92.3 |
| FTS AND (PostgreSQL) | 17.0 [13.0, 21.3] | 13.5 [10.1, 17.1] | 12.3 | 12.3 | 9.7 | 18.0 |
| FTS OR (PostgreSQL, or-rank-len) | 49.3 [43.7, 55.0] | 28.6 [24.8, 32.6] | 22.3 | 22.3 | 12.0 | 85.0 |
| Dense exact (NumPy) | 62.3 [56.7, 67.7] | 39.1 [34.8, 43.3] | 31.9 | 31.9 | 20.7 | 89.7 |
| Dense HNSW (Chroma) | 60.0 [54.3, 65.3] | 37.9 [33.5, 42.2] | 31.1 | 31.1 | 20.3 | 84.3 |
| Dense HNSW (pgvector) | 59.7 [54.0, 65.0] | 37.7 [33.4, 42.0] | 30.9 | 30.9 | 20.3 | 85.0 |
| Hybrid Python, RRF defaults | 67.7 [62.3, 73.0] | 42.3 [38.2, 46.5] | 34.5 | 34.5 | 22.0 | 95.3 |
| Hybrid Python, tuned | 69.7 [64.3, 74.7] | 43.7 [39.6, 47.9] | 35.7 | 35.7 | 22.3 | 95.3 |
| Hybrid PostgreSQL AND, tuned | 62.0 [56.3, 67.3] | 38.8 [34.6, 43.0] | 31.6 | 31.6 | 19.3 | 86.7 |
| Hybrid PostgreSQL OR, RRF defaults | 63.3 [57.7, 68.7] | 38.4 [34.3, 42.5] | 30.7 | 30.7 | 19.0 | 92.0 |
| Hybrid PostgreSQL OR, tuned | 63.3 [57.7, 68.7] | 38.4 [34.3, 42.5] | 30.7 | 30.7 | 19.0 | 92.0 |
| Ablation Python: no dense channel | 62.3 [56.7, 67.7] | 39.6 [35.4, 43.9] | 32.6 | 32.6 | 20.7 | 92.3 |
| Ablation Python: no lexical channel | 60.0 [54.3, 65.3] | 37.9 [33.5, 42.2] | 31.1 | 31.1 | 20.3 | 84.3 |

Paired comparisons (two-sided randomization test, Holm-corrected):

| A | B | Metric | A − B (points) | p (Holm) |
|---|---|---|---|---|
| Hybrid Python, tuned | BM25 (Python) | recall@10 | +7.3 | 0.0014 |
| Hybrid Python, tuned | BM25 (Python) | ndcg@10 | +4.1 | 0.0175 |
| Hybrid Python, tuned | Dense exact (NumPy) | recall@10 | +7.3 | 0.0175 |
| Hybrid Python, tuned | Dense exact (NumPy) | ndcg@10 | +4.7 | 0.0090 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | recall@10 | +14.0 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | ndcg@10 | +9.7 | 0.0014 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | recall@10 | +6.3 | 0.0112 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | ndcg@10 | +5.4 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | recall@10 | +1.3 | 1.0000 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | ndcg@10 | -0.4 | 1.0000 |
| Hybrid Python, tuned | Ablation Python: no dense channel | recall@10 | +7.3 | 0.0014 |
| Hybrid Python, tuned | Ablation Python: no dense channel | ndcg@10 | +4.1 | 0.0175 |
| BM25 (Python) | Dense exact (NumPy) | recall@10 | +0.0 | 1.0000 |
| BM25 (Python) | Dense exact (NumPy) | ndcg@10 | +0.6 | 1.0000 |

Recall@10 by question type:

| Group | n | BM25 (Python) | Dense exact (NumPy) | Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned |
|---|---|---|---|---|---|
| 1 relevant passage | 300 | 62.3 | 62.3 | 69.7 | 63.3 |
| low word overlap (< 0.60) | 84 | 33.3 | 51.2 | 51.2 | 35.7 |
| medium word overlap | 60 | 50.0 | 61.7 | 63.3 | 56.7 |
| high word overlap (>= 0.75) | 156 | 82.7 | 68.6 | 82.1 | 80.8 |

## Retrieval quality, split `heldout` (1454 questions)

Questions have 4.5 content words on average, 3.1 of which appear in the relevant passage (share: mean 0.70, median 0.75; 20.1% of questions have every content word in it).

| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |
|---|---|---|---|---|---|---|
| BM25 (Python) | 57.8 [55.3, 60.4] | 37.2 [35.3, 39.2] | 30.8 | 30.8 | 20.2 | 89.1 |
| FTS AND (PostgreSQL) | 16.9 [15.0, 18.9] | 13.1 [11.5, 14.7] | 11.9 | 11.9 | 9.1 | 19.9 |
| FTS OR (PostgreSQL, or-rank-len) | 46.6 [44.1, 49.2] | 27.9 [26.1, 29.7] | 22.1 | 22.1 | 12.9 | 81.2 |
| Dense exact (NumPy) | 57.7 [55.2, 60.2] | 36.5 [34.6, 38.4] | 29.8 | 29.8 | 18.0 | 87.4 |
| Dense HNSW (Chroma) | 55.6 [53.0, 58.1] | 35.1 [33.2, 37.0] | 28.7 | 28.7 | 17.3 | 83.0 |
| Dense HNSW (pgvector) | 56.3 [53.7, 58.8] | 35.5 [33.6, 37.4] | 29.0 | 29.0 | 17.5 | 84.5 |
| Hybrid Python, RRF defaults | 61.9 [59.4, 64.4] | 39.3 [37.4, 41.2] | 32.3 | 32.3 | 20.2 | 92.9 |
| Hybrid Python, tuned | 63.5 [61.1, 66.0] | 40.4 [38.5, 42.3] | 33.2 | 33.2 | 20.7 | 92.9 |
| Hybrid PostgreSQL AND, tuned | 60.4 [57.8, 63.0] | 38.4 [36.5, 40.4] | 31.6 | 31.6 | 20.1 | 86.5 |
| Hybrid PostgreSQL OR, RRF defaults | 59.1 [56.5, 61.6] | 35.9 [34.0, 37.8] | 28.7 | 28.7 | 16.9 | 91.5 |
| Hybrid PostgreSQL OR, tuned | 59.1 [56.5, 61.6] | 35.9 [34.0, 37.8] | 28.7 | 28.7 | 16.9 | 91.5 |
| Ablation Python: no dense channel | 57.8 [55.3, 60.4] | 37.2 [35.3, 39.2] | 30.8 | 30.8 | 20.2 | 89.1 |
| Ablation Python: no lexical channel | 55.6 [53.0, 58.1] | 35.1 [33.2, 37.0] | 28.7 | 28.7 | 17.3 | 83.0 |

Paired comparisons (two-sided randomization test, Holm-corrected):

| A | B | Metric | A − B (points) | p (Holm) |
|---|---|---|---|---|
| Hybrid Python, tuned | BM25 (Python) | recall@10 | +5.7 | 0.0014 |
| Hybrid Python, tuned | BM25 (Python) | ndcg@10 | +3.2 | 0.0014 |
| Hybrid Python, tuned | Dense exact (NumPy) | recall@10 | +5.8 | 0.0014 |
| Hybrid Python, tuned | Dense exact (NumPy) | ndcg@10 | +3.9 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | recall@10 | +12.4 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | ndcg@10 | +8.0 | 0.0014 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | recall@10 | +4.5 | 0.0014 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | ndcg@10 | +4.5 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | recall@10 | -1.3 | 0.7703 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | ndcg@10 | -2.6 | 0.0020 |
| Hybrid Python, tuned | Ablation Python: no dense channel | recall@10 | +5.7 | 0.0014 |
| Hybrid Python, tuned | Ablation Python: no dense channel | ndcg@10 | +3.2 | 0.0014 |
| BM25 (Python) | Dense exact (NumPy) | recall@10 | +0.1 | 0.9611 |
| BM25 (Python) | Dense exact (NumPy) | ndcg@10 | +0.7 | 0.8521 |

Recall@10 by question type:

| Group | n | BM25 (Python) | Dense exact (NumPy) | Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned |
|---|---|---|---|---|---|
| 1 relevant passage | 1454 | 57.8 | 57.7 | 63.5 | 59.1 |
| low word overlap (< 0.60) | 393 | 28.5 | 45.3 | 42.5 | 29.3 |
| medium word overlap | 560 | 60.2 | 59.3 | 66.1 | 64.5 |
| high word overlap (>= 0.80) | 501 | 78.2 | 65.7 | 77.2 | 76.4 |

Published reference points (Rosenthal et al. (2025), TACL / arXiv:2404.02103, answerable dev questions): BM25 ndcg@10 40, recall@10 67; all-MiniLM-L6-v2 ndcg@10 53, recall@10 79; BGE-base ndcg@10 61, recall@10 85; E5-base-v2 ndcg@10 64, recall@10 87. Our implementations differ (tokenizer, BM25 library, passage text), so compare orders of magnitude.

## Fusion settings (chosen on `tune`, then frozen)

- PostgreSQL lexical variant: `or-rank-len` (Recall@10 of each variant alone on `tune`: and-cd 21.0, or-rank-len 47.8)
- Python: `{"rrf_k": 10, "pool": 100, "weights": {"lexical": 1.0, "dense": 1.0, "ref": 0.0}}`
- PostgreSQL: `{"rrf_k": 60, "pool": 100, "weights": {"lexical": 1.0, "dense": 1.0, "ref": 0.0}}`

## Build (178,890 passages)

| | Python (Chroma + rank_bm25) | PostgreSQL (pgvector + FTS) |
|---|---|---|
| Load / ingest | Chroma 64.9 s | COPY 30.1 s |
| Indexes | BM25 22.0 s | HNSW 34.3 s, GIN 8.1 s |
| Size | process RAM +643 MB | table 869 MB, HNSW 233 MB, GIN 48 MB |

## Latency (500 questions of `heldout` after 50 warm-up, one client, 4 vCPU, 15.7 GB, Python 3.13.18)

| | P50 ms | P95 ms |
|---|---|---|
| Query encoding (`wordllama-256`, same for both) | 0.1 | 0.1 |
| Python hybrid search | 249.3 | 411.1 |
|   of which BM25 (rank_bm25) | 246.7 | 408.8 |
|   of which Chroma HNSW | 2.5 | 3.9 |
| PostgreSQL hybrid (OR), one SQL statement | 73.4 | 180.1 |
| PostgreSQL hybrid (AND), one SQL statement | 4.2 | 6.5 |

- Same top 10 as the offline fusion used for the quality tables: Python 99.8%, PostgreSQL OR 100.0%, AND 100.0%.
- HNSW Recall@10 against exact search (m=16, ef_construction=64, ef_search=100): Chroma 93.0%, pgvector 94.9%.
- Cold start: Python reopens Chroma in 0.7 s and rebuilds BM25 in 19.7 s; PostgreSQL connects in 28 ms.
- Query plan of one hybrid query: `explain_hybrid_or.txt`.
