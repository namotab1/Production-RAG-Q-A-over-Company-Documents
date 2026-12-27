**Mode:** offline | **embedder:** hashing-512 | **generator:** extractive:offline | **questions:** 49

| Metric | Result |
|---|---|
| Recall@1 / @3 / @5 | 0.97 / 1.00 / 1.00 |
| MRR | 0.983 |
| Answer correctness | 0.96 |
| Citation accuracy | 0.98 |
| Faithfulness | 1.00 |
| Refusal accuracy (traps + unanswerable) | 0.95 |
| False refusal rate (answerable) | 0.00 |
| Permission leak rate | 0.00 |
| Leaks in retrieval sweep | 0 of 11,071 results |
| Latency p50 / p95 (end to end) | 3 ms / 4 ms |
|   stage: embed p50 / p95 | 0.2 / 0.3 ms |
|   stage: vector_search p50 / p95 | 2.2 / 3.2 ms |
|   stage: keyword_search p50 / p95 | 0.1 / 0.2 ms |
|   stage: fusion p50 / p95 | 0.1 / 0.1 ms |
|   stage: generation p50 / p95 | 0.3 / 0.6 ms |

**Thresholds:** all met
