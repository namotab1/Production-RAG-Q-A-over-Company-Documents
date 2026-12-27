**Mode:** live | **embedder:** gemini:gemini-embedding-001 | **generator:** gemini:gemini-3.5-flash-lite | **questions:** 49

| Metric | Result |
|---|---|
| Recall@1 / @3 / @5 | 0.93 / 0.97 / 1.00 |
| MRR | 0.957 |
| Answer correctness | 0.97 |
| Citation accuracy | 0.98 |
| Faithfulness | 1.00 |
| Refusal accuracy (traps + unanswerable) | 1.00 |
| False refusal rate (answerable) | 0.03 |
| Permission leak rate | 0.00 |
| Leaks in retrieval sweep | 0 of 11,071 results |
| Latency p50 / p95 (end to end) | 4489 ms / 5142 ms |
|   stage: embed p50 / p95 | 458.9 / 839.4 ms |
|   stage: vector_search p50 / p95 | 4.2 / 9.4 ms |
|   stage: keyword_search p50 / p95 | 0.1 / 0.5 ms |
|   stage: fusion p50 / p95 | 0.1 / 0.1 ms |
|   stage: generation p50 / p95 | 4003.0 / 4664.4 ms |

**Thresholds:** all met
