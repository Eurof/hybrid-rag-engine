# Hybrid RAG Retrieval Benchmark Results

- **Timestamp:** 2026-12-15 09:47:29 UTC
- **Dataset:** 14 multilingual passages (EN/RU), 18 queries
- **Dense Model:** `intfloat/multilingual-e5-small`
- **Reranker Model:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- **RRF Smoothing (`k`):** 60

| Configuration | Hit Rate@3 | MRR@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| BM25 only | 100.0% | 0.9722 | 0.13 |
| Dense only | 100.0% | 0.9444 | 13.43 |
| Hybrid RRF | 100.0% | 0.9722 | 14.38 |
| Hybrid RRF + Reranker | 100.0% | 1.0000 | 457.87 |
