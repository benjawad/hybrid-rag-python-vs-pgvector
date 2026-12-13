# ObliQA: synthetic (GPT-4) questions on ADGM financial regulations — encoder `wordllama-256`

## Retrieval quality, split `test` (2786 questions)

Questions have 14.8 content words on average, 8.7 of which appear in the relevant passage (share: mean 0.59, median 0.60; 0.5% of questions have every content word in it).

| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |
|---|---|---|---|---|---|---|
| BM25 (Python) | 76.7 [75.3, 78.1] | 67.5 [66.1, 68.9] | 62.2 | 69.4 | 60.8 | 88.2 |
| FTS AND (PostgreSQL) | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | 0.3 | 0.3 | 0.3 | 0.4 |
| FTS OR (PostgreSQL, or-rank-len) | 71.7 [70.2, 73.2] | 62.5 [61.0, 63.9] | 57.3 | 64.0 | 56.1 | 85.9 |
| Dense exact (NumPy) | 61.3 [59.6, 63.0] | 49.3 [47.7, 50.8] | 43.8 | 48.8 | 39.8 | 79.6 |
| Dense HNSW (Chroma) | 59.8 [58.1, 61.5] | 48.1 [46.6, 49.7] | 42.8 | 47.7 | 38.9 | 76.7 |
| Dense HNSW (pgvector) | 60.1 [58.4, 61.8] | 48.5 [46.9, 50.0] | 43.1 | 48.1 | 39.3 | 77.3 |
| Hybrid Python, RRF defaults | 71.8 [70.3, 73.3] | 58.5 [57.1, 60.0] | 52.3 | 58.3 | 47.8 | 87.7 |
| Hybrid Python, tuned | 76.8 [75.4, 78.2] | 63.9 [62.6, 65.3] | 57.5 | 64.3 | 52.3 | 88.3 |
| Hybrid PostgreSQL AND, tuned | 58.8 [57.1, 60.5] | 44.0 [42.5, 45.4] | 37.7 | 42.2 | 31.1 | 77.5 |
| Hybrid PostgreSQL OR, RRF defaults | 71.5 [69.9, 73.0] | 59.1 [57.7, 60.6] | 53.2 | 59.3 | 49.3 | 86.0 |
| Hybrid PostgreSQL OR, tuned | 74.2 [72.7, 75.6] | 63.1 [61.7, 64.5] | 57.3 | 64.1 | 54.2 | 86.4 |
| Ablation Python: no ref channel | 77.0 [75.6, 78.3] | 65.8 [64.5, 67.2] | 60.0 | 66.9 | 56.7 | 88.3 |
| Ablation Python: no dense channel | 76.5 [75.1, 77.9] | 64.5 [63.1, 65.9] | 58.4 | 65.2 | 54.6 | 88.2 |
| Ablation Python: no lexical channel | 58.4 [56.7, 60.2] | 45.8 [44.2, 47.3] | 40.2 | 44.9 | 35.9 | 77.0 |

Paired comparisons (two-sided randomization test, Holm-corrected):

| A | B | Metric | A − B (points) | p (Holm) |
|---|---|---|---|---|
| Hybrid Python, tuned | BM25 (Python) | recall@10 | +0.1 | 0.6772 |
| Hybrid Python, tuned | BM25 (Python) | ndcg@10 | -3.6 | 0.0016 |
| Hybrid Python, tuned | Dense exact (NumPy) | recall@10 | +15.5 | 0.0016 |
| Hybrid Python, tuned | Dense exact (NumPy) | ndcg@10 | +14.7 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | recall@10 | +2.5 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | ndcg@10 | +0.6 | 0.2300 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | recall@10 | +2.6 | 0.0016 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | ndcg@10 | +0.8 | 0.1434 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | recall@10 | +15.4 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | ndcg@10 | +19.1 | 0.0016 |
| Hybrid Python, tuned | Ablation Python: no dense channel | recall@10 | +0.3 | 0.4968 |
| Hybrid Python, tuned | Ablation Python: no dense channel | ndcg@10 | -0.6 | 0.2300 |
| BM25 (Python) | Dense exact (NumPy) | recall@10 | +15.4 | 0.0016 |
| BM25 (Python) | Dense exact (NumPy) | ndcg@10 | +18.2 | 0.0016 |
| Hybrid Python, tuned | Ablation Python: no ref channel | recall@10 | -0.2 | 0.2316 |
| Hybrid Python, tuned | Ablation Python: no ref channel | ndcg@10 | -1.9 | 0.0016 |

Recall@10 by question type:

| Group | n | BM25 (Python) | Dense exact (NumPy) | Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned |
|---|---|---|---|---|---|
| 1 relevant passage | 2126 | 84.8 | 69.5 | 85.0 | 82.6 |
| 2+ relevant passages | 660 | 50.7 | 34.9 | 50.4 | 46.9 |
| low word overlap (< 0.53) | 919 | 56.1 | 38.8 | 56.9 | 48.8 |
| medium word overlap | 810 | 85.7 | 68.5 | 85.9 | 85.9 |
| high word overlap (>= 0.67) | 1057 | 87.8 | 75.4 | 87.2 | 87.2 |
| cites a rule number | 336 | 89.2 | 69.6 | 87.6 | 86.3 |
| no rule number | 2450 | 75.0 | 60.2 | 75.3 | 72.5 |

Published reference points (Gokhan et al. (2024), arXiv:2409.05677, test split): BM25 recall@10 76.1, map@10 62.4; SPLADEv2 recall@10 75.7, map@10 60.4; ColBERTv2 recall@10 77.7, map@10 63.0; NV-Embed-v2 recall@10 78.3, map@10 63.5; BGE-EN-ICL (5-shot) recall@10 79.3, map@10 64.4. Our implementations differ (tokenizer, BM25 library, passage text), so compare orders of magnitude.

## Fusion settings (chosen on `dev`, then frozen)

- PostgreSQL lexical variant: `or-rank-len` (Recall@10 of each variant alone on `dev`: and-cd 0.1, or-cd 1.4, or-cd-len 7.1, or-rank-len 72.8, or-cd-len2 34.7, or-rank-len2 15.2)
- Python: `{"rrf_k": 10, "pool": 100, "weights": {"lexical": 1.0, "dense": 0.5, "ref": 1.0}}`
- PostgreSQL: `{"rrf_k": 10, "pool": 100, "weights": {"lexical": 1.0, "dense": 0.5, "ref": 1.0}}`

## Build (13,012 passages)

| | Python (Chroma + rank_bm25) | PostgreSQL (pgvector + FTS) |
|---|---|---|
| Load / ingest | Chroma 7.4 s | COPY 2.6 s |
| Indexes | BM25 0.9 s | HNSW 2.0 s, GIN 0.2 s |
| Size | process RAM +116 MB | table 52 MB, HNSW 17 MB, GIN 2 MB |

## Latency (500 questions of `test` after 50 warm-up, one client, 4 vCPU, 15.7 GB, Python 3.13.18)

| | P50 ms | P95 ms |
|---|---|---|
| Query encoding (`wordllama-256`, same for both) | 0.1 | 0.2 |
| Python hybrid search | 30.7 | 51.0 |
|   of which BM25 (rank_bm25) | 28.3 | 47.2 |
|   of which Chroma HNSW | 2.2 | 3.5 |
| PostgreSQL hybrid (OR), one SQL statement | 30.2 | 47.7 |
| PostgreSQL hybrid (AND), one SQL statement | 2.6 | 3.7 |

- Same top 10 as the offline fusion used for the quality tables: Python 85.2%, PostgreSQL OR 96.8%, AND 98.6%.
- HNSW Recall@10 against exact search (m=16, ef_construction=64, ef_search=100): Chroma 98.6%, pgvector 99.1%.
- Cold start: Python reopens Chroma in 0.8 s and rebuilds BM25 in 1.0 s; PostgreSQL connects in 16 ms.
- Query plan of one hybrid query: `explain_hybrid_or.txt`.
