# Summary across benchmarks

Recall@10 in %, fusion tuned on each benchmark's tuning split. Shared words = content words (stemmed, stop words removed) of the question found in its relevant passage, out of the question's total. Latency = P50 ms of a hybrid search (Python / PostgreSQL), query encoding excluded.

| Dataset | Split (questions) | Encoder | Shared words | BM25 | PG full-text OR | Dense | Hybrid Python | Hybrid PostgreSQL | Latency P50 Py / PG |
|---|---|---|---|---|---|---|---|---|---|
| obliqa | test (2786) | minilm-l6 | 8.7 / 14.8 | 76.7 | 71.7 | 62.3 | 77.6 | 74.7 | 31 / 30 |
| obliqa | test (2786) | wordllama-256 | 8.7 / 14.8 | 76.7 | 71.7 | 61.3 | 76.8 | 74.2 | 31 / 30 |
| clapnq | dev (300) | minilm-l6 | 3.0 / 4.4 | 62.3 | 49.3 | 79.0 | 77.7 | 78.7 |  |
| clapnq | heldout (1454) | minilm-l6 | 3.1 / 4.5 | 57.8 | 46.6 | 77.9 | 77.0 | 76.6 | 248 / 71 |
| clapnq | dev (300) | wordllama-256 | 3.0 / 4.4 | 62.3 | 49.3 | 62.3 | 69.7 | 63.3 |  |
| clapnq | heldout (1454) | wordllama-256 | 3.1 / 4.5 | 57.8 | 46.6 | 57.7 | 63.5 | 59.1 | 249 / 73 |

Details: `results/<dataset>/<encoder>/REPORT.md`.
