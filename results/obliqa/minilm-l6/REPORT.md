# ObliQA: synthetic (GPT-4) questions on ADGM financial regulations — encoder `minilm-l6`

## Retrieval quality, split `test` (2786 questions)

Questions have 14.8 content words on average, 8.7 of which appear in the relevant passage (share: mean 0.59, median 0.60; 0.5% of questions have every content word in it).

| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |
|---|---|---|---|---|---|---|
| BM25 (Python) | 76.7 [75.3, 78.1] | 67.5 [66.1, 68.9] | 62.2 | 69.4 | 60.8 | 88.2 |
| FTS AND (PostgreSQL) | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | 0.3 | 0.3 | 0.3 | 0.4 |
| FTS OR (PostgreSQL, or-rank-len) | 71.7 [70.2, 73.2] | 62.5 [61.0, 63.9] | 57.3 | 64.0 | 56.1 | 85.9 |
| Dense exact (NumPy) | 62.3 [60.6, 63.9] | 49.6 [48.0, 51.1] | 44.0 | 48.5 | 38.9 | 81.2 |
| Dense HNSW (Chroma) | 57.8 [56.1, 59.5] | 46.1 [44.5, 47.6] | 40.9 | 45.3 | 36.3 | 73.6 |
| Dense HNSW (pgvector) | 58.3 [56.6, 60.0] | 46.4 [44.9, 48.0] | 41.2 | 45.6 | 36.5 | 74.9 |
| Hybrid Python, RRF defaults | 72.0 [70.5, 73.5] | 57.7 [56.2, 59.1] | 51.2 | 56.9 | 46.0 | 88.4 |
| Hybrid Python, tuned | 77.6 [76.2, 78.9] | 64.9 [63.5, 66.2] | 58.5 | 65.2 | 53.3 | 88.6 |
| Hybrid PostgreSQL AND, tuned | 57.3 [55.6, 59.0] | 42.6 [41.1, 44.1] | 36.5 | 40.5 | 29.2 | 75.4 |
| Hybrid PostgreSQL OR, RRF defaults | 71.9 [70.3, 73.4] | 58.3 [56.8, 59.7] | 52.0 | 57.9 | 47.1 | 87.1 |
| Hybrid PostgreSQL OR, tuned | 74.7 [73.3, 76.2] | 62.3 [60.9, 63.7] | 56.1 | 62.5 | 51.3 | 87.1 |
| Ablation Python: no ref channel | 77.7 [76.4, 79.1] | 66.8 [65.5, 68.2] | 61.0 | 67.9 | 57.7 | 88.6 |
| Ablation Python: no dense channel | 76.5 [75.1, 77.9] | 64.5 [63.2, 65.9] | 58.4 | 65.2 | 54.5 | 88.2 |
| Ablation Python: no lexical channel | 57.0 [55.3, 58.8] | 44.2 [42.6, 45.7] | 38.7 | 42.9 | 33.3 | 74.3 |

Paired comparisons (two-sided randomization test, Holm-corrected):

| A | B | Metric | A − B (points) | p (Holm) |
|---|---|---|---|---|
| Hybrid Python, tuned | BM25 (Python) | recall@10 | +0.9 | 0.0108 |
| Hybrid Python, tuned | BM25 (Python) | ndcg@10 | -2.6 | 0.0016 |
| Hybrid Python, tuned | Dense exact (NumPy) | recall@10 | +15.3 | 0.0016 |
| Hybrid Python, tuned | Dense exact (NumPy) | ndcg@10 | +15.3 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | recall@10 | +3.0 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | FTS OR (PostgreSQL, or-rank-len) | ndcg@10 | -0.2 | 0.6756 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | recall@10 | +2.8 | 0.0016 |
| Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned | ndcg@10 | +2.6 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | recall@10 | +17.4 | 0.0016 |
| Hybrid PostgreSQL OR, tuned | Hybrid PostgreSQL AND, tuned | ndcg@10 | +19.7 | 0.0016 |
| Hybrid Python, tuned | Ablation Python: no dense channel | recall@10 | +1.1 | 0.0020 |
| Hybrid Python, tuned | Ablation Python: no dense channel | ndcg@10 | +0.4 | 0.4882 |
| BM25 (Python) | Dense exact (NumPy) | recall@10 | +14.4 | 0.0016 |
| BM25 (Python) | Dense exact (NumPy) | ndcg@10 | +17.9 | 0.0016 |
| Hybrid Python, tuned | Ablation Python: no ref channel | recall@10 | -0.1 | 0.0993 |
| Hybrid Python, tuned | Ablation Python: no ref channel | ndcg@10 | -1.9 | 0.0016 |

Recall@10 by question type:

| Group | n | BM25 (Python) | Dense exact (NumPy) | Hybrid Python, tuned | Hybrid PostgreSQL OR, tuned |
|---|---|---|---|---|---|
| 1 relevant passage | 2126 | 84.8 | 69.8 | 85.7 | 83.3 |
| 2+ relevant passages | 660 | 50.7 | 37.8 | 51.4 | 47.3 |
| low word overlap (< 0.53) | 919 | 56.1 | 42.3 | 58.1 | 50.0 |
| medium word overlap | 810 | 85.7 | 67.6 | 86.5 | 86.5 |
| high word overlap (>= 0.67) | 1057 | 87.8 | 75.5 | 87.7 | 87.3 |
| cites a rule number | 336 | 89.2 | 71.4 | 87.9 | 85.8 |
| no rule number | 2450 | 75.0 | 61.0 | 76.2 | 73.2 |

Published reference points (Gokhan et al. (2024), arXiv:2409.05677, test split): BM25 recall@10 76.1, map@10 62.4; SPLADEv2 recall@10 75.7, map@10 60.4; ColBERTv2 recall@10 77.7, map@10 63.0; NV-Embed-v2 recall@10 78.3, map@10 63.5; BGE-EN-ICL (5-shot) recall@10 79.3, map@10 64.4. Our implementations differ (tokenizer, BM25 library, passage text), so compare orders of magnitude.

## Fusion settings (chosen on `dev`, then frozen)

- PostgreSQL lexical variant: `or-rank-len` (Recall@10 of each variant alone on `dev`: and-cd 0.1, or-cd 1.4, or-cd-len 7.1, or-rank-len 72.8, or-cd-len2 34.7, or-rank-len2 15.2)
- Python: `{"rrf_k": 10, "pool": 100, "weights": {"lexical": 1.0, "dense": 0.5, "ref": 1.0}}`
- PostgreSQL: `{"rrf_k": 30, "pool": 100, "weights": {"lexical": 1.0, "dense": 0.5, "ref": 1.0}}`

## Build (13,012 passages)

| | Python (Chroma + rank_bm25) | PostgreSQL (pgvector + FTS) |
|---|---|---|
| Load / ingest | Chroma 4.8 s | COPY 2.5 s |
| Indexes | BM25 1.0 s | HNSW 1.9 s, GIN 0.1 s |
| Size | process RAM +103 MB | table 67 MB, HNSW 25 MB, GIN 2 MB |

## Latency (500 questions of `test` after 50 warm-up, one client, 4 vCPU, 15.7 GB, Python 3.13.18)

| | P50 ms | P95 ms |
|---|---|---|
| Query encoding (`minilm-l6`, same for both) | 5.1 | 7.2 |
| Python hybrid search | 31.4 | 64.1 |
|   of which BM25 (rank_bm25) | 28.5 | 60.6 |
|   of which Chroma HNSW | 2.3 | 3.4 |
| PostgreSQL hybrid (OR), one SQL statement | 30.4 | 47.7 |
| PostgreSQL hybrid (AND), one SQL statement | 3.1 | 5.1 |

- Same top 10 as the offline fusion used for the quality tables: Python 100.0%, PostgreSQL OR 100.0%, AND 100.0%.
- HNSW Recall@10 against exact search (m=16, ef_construction=64, ef_search=100): Chroma 95.4%, pgvector 95.8%.
- Cold start: Python reopens Chroma in 0.1 s and rebuilds BM25 in 0.8 s; PostgreSQL connects in 22 ms.
- Query plan of one hybrid query: `explain_hybrid_or.txt`.
