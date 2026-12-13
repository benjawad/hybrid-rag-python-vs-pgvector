# CLAPnq: natural Google search questions (Natural Questions) over Wikipedia passages — encoder `minilm-l6`

## Retrieval quality, split `dev` (300 questions)

Questions have 4.4 content words on average, 3.0 of which appear in the relevant passage (share: mean 0.69, median 0.75; 18.3% of questions have every content word in it).

| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |
|---|---|---|---|---|---|---|
| BM25 (Python) | 62.3 [56.7, 67.7] | 39.6 [35.4, 43.9] | 32.6 | 32.6 | 20.7 | 92.3 |
| FTS AND (PostgreSQL) | 17.0 [13.0, 21.3] | 13.5 [10.1, 17.1] | 12.3 | 12.3 | 9.7 | 18.0 |
| FTS OR (PostgreSQL, or-rank-len) | 49.3 [43.7, 55.0] | 28.6 [24.8, 32.6] | 22.3 | 22.3 | 12.0 | 85.0 |
| Dense exact (NumPy) | 79.0 [74.3, 83.3] | 52.1 [48.0, 56.2] | 43.7 | 43.7 | 28.0 | 97.3 |
| Dense HNSW (Chroma) | 77.7 [73.0, 82.3] | 51.2 [47.1, 55.4] | 42.9 | 42.9 | 27.3 | 95.7 |
| Dense HNSW (pgvector) | 77.7 [73.0, 82.3] | 51.0 [46.9, 55.1] | 42.6 | 42.6 | 27.0 | 96.0 |
| Hybrid Python, RRF defaults | 74.7 [69.7, 79.3] | 48.3 [44.3, 52.4] | 40.0 | 40.0 | 25.0 | 98.0 |
| Hybrid Python, tuned | 77.7 [73.0, 82.3] | 51.5 [47.4, 55.7] | 43.2 | 43.2 | 27.3 | 97.7 |
| Hybrid PostgreSQL AND, tuned | 79.3 [74.7, 84.0] | 52.5 [48.4, 56.6] | 44.1 | 44.1 | 28.3 | 96.0 |
| Hybrid PostgreSQL OR, RRF defaults | 71.3 [66.0, 76.3] | 43.5 [39.5, 47.5] | 34.9 | 34.9 | 20.0 | 97.3 |
| Hybrid PostgreSQL OR, tuned | 78.7 [74.0, 83.3] | 51.2 [47.2, 55.3] | 42.6 | 42.6 | 26.3 | 97.7 |
| Ablation Python: no dense channel | 62.3 [56.7, 67.7] | 39.6 [35.4, 43.9] | 32.6 | 32.6 | 20.7 | 92.3 |
| Ablation Python: no lexical channel | 77.7 [73.0, 82.3] | 51.2 [47.1, 55.4] | 42.9 | 42.9 | 27.3 | 95.7 |

Paired comparisons (two-sided randomization test, Holm-corrected):

| A | B | Metric | A − B (points) | p (Holm) |
|---|---|---|---|---|
| Hybrid Python, tuned | BM25 (Python) | recall@10 | +15.3 | 0.0014 |
| Hybrid Python, tuned | BM25 (Python) | ndcg@10 | +11.9 | 0.0014 |
| Hybrid Python, tuned | Dense exact (NumPy) | recall@10 | -1.3 | 1.0000 |
| Hybrid Python, tuned | Dense exact (NumPy) | ndcg@10 | -0.6 | 1.0000 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | recall@10 | +29.3 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | ndcg@10 | +22.6 | 0.0014 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | recall@10 | -1.0 | 1.0000 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | ndcg@10 | +0.3 | 1.0000 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | recall@10 | -0.7 | 1.0000 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | ndcg@10 | -1.3 | 0.8969 |
| Hybrid Python, tuned | Ablation Python: no dense channel | recall@10 | +15.3 | 0.0014 |
| Hybrid Python, tuned | Ablation Python: no dense channel | ndcg@10 | +11.9 | 0.0014 |
| BM25 (Python) | Dense exact (NumPy) | recall@10 | -16.7 | 0.0014 |
| BM25 (Python) | Dense exact (NumPy) | ndcg@10 | -12.5 | 0.0014 |

Recall@10 by question type:

| Group | n | BM25 (Python) | Dense exact (NumPy) | Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned |
|---|---|---|---|---|---|
| 1 relevant passage | 300 | 62.3 | 79.0 | 77.7 | 78.7 |
| low word overlap (< 0.60) | 84 | 33.3 | 66.7 | 63.1 | 64.3 |
| medium word overlap | 60 | 50.0 | 83.3 | 81.7 | 80.0 |
| high word overlap (>= 0.75) | 156 | 82.7 | 84.0 | 84.0 | 85.9 |

## Retrieval quality, split `heldout` (1454 questions)

Questions have 4.5 content words on average, 3.1 of which appear in the relevant passage (share: mean 0.70, median 0.75; 20.1% of questions have every content word in it).

| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |
|---|---|---|---|---|---|---|
| BM25 (Python) | 57.8 [55.3, 60.4] | 37.2 [35.3, 39.2] | 30.8 | 30.8 | 20.2 | 89.1 |
| FTS AND (PostgreSQL) | 16.9 [15.0, 18.9] | 13.1 [11.5, 14.7] | 11.9 | 11.9 | 9.1 | 19.9 |
| FTS OR (PostgreSQL, or-rank-len) | 46.6 [44.1, 49.2] | 27.9 [26.1, 29.7] | 22.1 | 22.1 | 12.9 | 81.2 |
| Dense exact (NumPy) | 77.9 [75.7, 79.9] | 50.6 [48.8, 52.5] | 42.1 | 42.1 | 26.4 | 98.3 |
| Dense HNSW (Chroma) | 76.6 [74.4, 78.7] | 49.9 [48.1, 51.8] | 41.5 | 41.5 | 26.1 | 96.5 |
| Dense HNSW (pgvector) | 76.7 [74.5, 78.8] | 49.9 [48.1, 51.8] | 41.5 | 41.5 | 26.1 | 96.6 |
| Hybrid Python, RRF defaults | 71.7 [69.4, 73.9] | 46.9 [45.0, 48.8] | 39.2 | 39.2 | 26.0 | 98.2 |
| Hybrid Python, tuned | 77.0 [74.8, 79.1] | 50.6 [48.8, 52.4] | 42.3 | 42.3 | 27.4 | 98.1 |
| Hybrid PostgreSQL AND, tuned | 77.1 [75.0, 79.2] | 51.3 [49.5, 53.2] | 43.2 | 43.2 | 28.3 | 96.9 |
| Hybrid PostgreSQL OR, RRF defaults | 66.6 [64.2, 69.1] | 41.7 [39.9, 43.6] | 34.0 | 34.0 | 21.0 | 97.8 |
| Hybrid PostgreSQL OR, tuned | 76.6 [74.5, 78.7] | 49.5 [47.7, 51.3] | 40.9 | 40.9 | 25.4 | 97.7 |
| Ablation Python: no dense channel | 57.8 [55.3, 60.4] | 37.2 [35.3, 39.2] | 30.8 | 30.8 | 20.2 | 89.1 |
| Ablation Python: no lexical channel | 76.6 [74.4, 78.7] | 49.9 [48.1, 51.8] | 41.5 | 41.5 | 26.1 | 96.5 |

Paired comparisons (two-sided randomization test, Holm-corrected):

| A | B | Metric | A − B (points) | p (Holm) |
|---|---|---|---|---|
| Hybrid Python, tuned | BM25 (Python) | recall@10 | +19.1 | 0.0014 |
| Hybrid Python, tuned | BM25 (Python) | ndcg@10 | +13.4 | 0.0014 |
| Hybrid Python, tuned | Dense exact (NumPy) | recall@10 | -0.9 | 0.4768 |
| Hybrid Python, tuned | Dense exact (NumPy) | ndcg@10 | -0.1 | 1.0000 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | recall@10 | +30.0 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | ndcg@10 | +21.6 | 0.0014 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | recall@10 | +0.3 | 1.0000 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | ndcg@10 | +1.1 | 0.0014 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | recall@10 | -0.5 | 1.0000 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | ndcg@10 | -1.8 | 0.0014 |
| Hybrid Python, tuned | Ablation Python: no dense channel | recall@10 | +19.1 | 0.0014 |
| Hybrid Python, tuned | Ablation Python: no dense channel | ndcg@10 | +13.4 | 0.0014 |
| BM25 (Python) | Dense exact (NumPy) | recall@10 | -20.0 | 0.0014 |
| BM25 (Python) | Dense exact (NumPy) | ndcg@10 | -13.4 | 0.0014 |

Recall@10 by question type:

| Group | n | BM25 (Python) | Dense exact (NumPy) | Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned |
|---|---|---|---|---|---|
| 1 relevant passage | 1454 | 57.8 | 77.9 | 77.0 | 76.6 |
| low word overlap (< 0.60) | 393 | 28.5 | 69.2 | 68.2 | 65.6 |
| medium word overlap | 560 | 60.2 | 78.8 | 77.5 | 78.8 |
| high word overlap (>= 0.80) | 501 | 78.2 | 83.6 | 83.2 | 82.8 |

Published reference points (Rosenthal et al. (2025), TACL / arXiv:2404.02103, answerable dev questions): BM25 ndcg@10 40, recall@10 67; all-MiniLM-L6-v2 ndcg@10 53, recall@10 79; BGE-base ndcg@10 61, recall@10 85; E5-base-v2 ndcg@10 64, recall@10 87. Our implementations differ (tokenizer, BM25 library, passage text), so compare orders of magnitude.

## Fusion settings (chosen on `tune`, then frozen)

- PostgreSQL lexical variant: `or-rank-len` (Recall@10 of each variant alone on `tune`: and-cd 21.0, or-cd 17.4, or-cd-len 22.0, or-rank-len 47.8, or-cd-len2 8.2, or-rank-len2 1.2)
- Python: `{"rrf_k": 10, "pool": 100, "weights": {"lexical": 1.0, "dense": 4.0, "ref": 0.0}}`
- PostgreSQL: `{"rrf_k": 10, "pool": 100, "weights": {"lexical": 1.0, "dense": 4.0, "ref": 0.0}}`

## Build (178,890 passages)

| | Python (Chroma + rank_bm25) | PostgreSQL (pgvector + FTS) |
|---|---|---|
| Load / ingest | Chroma 71.6 s | COPY 32.1 s |
| Indexes | BM25 17.3 s | HNSW 31.3 s, GIN 7.0 s |
| Size | process RAM +684 MB | table 1083 MB, HNSW 349 MB, GIN 47 MB |

## Latency (500 questions of `heldout` after 50 warm-up, one client, 4 vCPU, 15.7 GB, Python 3.13.18)

| | P50 ms | P95 ms |
|---|---|---|
| Query encoding (`minilm-l6`, same for both) | 2.5 | 4.0 |
| Python hybrid search | 247.9 | 474.7 |
|   of which BM25 (rank_bm25) | 244.8 | 471.1 |
|   of which Chroma HNSW | 2.6 | 3.6 |
| PostgreSQL hybrid (OR), one SQL statement | 70.6 | 178.4 |
| PostgreSQL hybrid (AND), one SQL statement | 3.2 | 4.6 |

- Same top 10 as the offline fusion used for the quality tables: Python 100.0%, PostgreSQL OR 100.0%, AND 100.0%.
- HNSW Recall@10 against exact search (m=16, ef_construction=64, ef_search=100): Chroma 98.3%, pgvector 98.5%.
- Cold start: Python reopens Chroma in 0.1 s and rebuilds BM25 in 18.1 s; PostgreSQL connects in 33 ms.
- Query plan of one hybrid query: `explain_hybrid_or.txt`.
