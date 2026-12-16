# Hybrid RAG Engine

A production-ready, locally deployable **multilingual (English & Russian)** Retrieval-Augmented Generation service combining dense semantic search (`intfloat/multilingual-e5-small` + FAISS), sparse lexical matching (`BM25Okapi`), **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), OpenAI-compatible answer generation with strict source citations, and an automated retrieval evaluation suite.
> **О проекте (RU):** Локально разворачиваемый мультиязычный (EN/RU) гибридный RAG-сервис для поиска по документам (PDF, Markdown, TXT). Объединяет векторный поиск (`multilingual-e5-small` + FAISS) и лексический поиск (`BM25`), слияние результатов через Reciprocal Rank Fusion (RRF), реранкинг (`Cross-Encoder`) и генерацию ответов с цитированием источников. Включает REST API на FastAPI, интерфейс на Streamlit, Docker Compose, автотесты (CI) и бенчмарк качества поиска (`Hit Rate@3`, `MRR@5`).

![Hybrid RAG Engine UI Demo](assets/demo.png)

## Architecture

```
Documents (PDF / MD / TXT)
   │
   ▼
DocumentLoader (recursive chunking with overlap + page/chunk metadata)
   ├──► DenseRetriever  ("passage: " + E5-small -> L2-norm -> FAISS IndexFlatIP)
   └──► SparseRetriever (EN/RU tokenizer + BM25Okapi)
           │
Query ─────┴──► Stage 1: Retrieval (dense | sparse | hybrid RRF, k=60)
                    │
                    ▼
                Stage 2: Optional Cross-Encoder Reranker (mmarco-mMiniLMv2)
                    │
                    ▼
                Stage 3: LLM Generation ([1], [2] citations) OR `retrieval_only` fallback
```

### Key Features

- **Multilingual EN/RU Pipeline:** Asymmetric E5 prefixes (`"passage: "` / `"query: "`), Cyrillic+Latin BM25 tokenization (including `ё` normalization), and multilingual Cross-Encoder reranking.
- **Persistent Vector Storage:** FAISS `IndexFlatIP` and chunk provenance metadata persist automatically to `INDEX_DIR` and reload on API startup.
- **Zero-Key Graceful Fallback:** If `LLM_API_KEY` is unset, the service runs in `retrieval_only` mode without failing, returning ranked source fragments, individual stage scores, and latency telemetry.
- **OpenAI-Compatible LLM Integration:** Works with OpenAI, OpenRouter, or local Ollama by configuring `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.
- **Stage Latency Instrumentation:** Every query reports `retrieval_ms`, `rerank_ms`, `generation_ms`, and `total_ms`.

## Project Structure

```text
.
├── src/
│   ├── config.py              # pydantic-settings configuration & logging
│   ├── schemas.py             # Pydantic v2 domain & API models
│   ├── pipeline.py            # Thread-safe RAGPipeline orchestrator
│   ├── ingestion/loader.py    # PDF/MD/TXT parsing & recursive chunker
│   ├── retrieval/
│   │   ├── dense.py           # multilingual-e5-small + FAISS IndexFlatIP
│   │   ├── sparse.py          # Multilingual BM25Okapi
│   │   ├── hybrid.py          # Custom Reciprocal Rank Fusion (RRF)
│   │   └── reranker.py        # mmarco-mMiniLMv2 Cross-Encoder reranker
│   ├── generation/llm.py      # OpenAI SDK client + retrieval_only fallback
│   └── api/main.py            # FastAPI app (/health, /ingest, /query)
├── ui/app.py                  # Streamlit demo client
├── eval/
│   ├── dataset.json           # 14 EN/RU passages & 18 benchmark queries
│   ├── benchmark.py           # CLI evaluator (Hit Rate@3, MRR@5, Latency)
│   └── results.md             # Generated benchmark report
├── tests/                     # Fast CI unit & API tests (mocked weights)
├── assets/                    # UI screenshot directory (assets/demo.png)
├── data/index/                # Runtime FAISS index & chunks (gitignored)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Local Setup & Execution

### 1. Install Dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

> **Note:** Leave `LLM_API_KEY=` empty in `.env` to run in `retrieval_only` mode, or provide a key for OpenAI / OpenRouter / Ollama (for Ollama, set `LLM_BASE_URL=http://localhost:11434/v1` and `LLM_API_KEY=ollama`).

### 2. Start the FastAPI Backend

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 3. Start the Streamlit Demo UI

In a separate terminal:

```bash
streamlit run ui/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

## Docker Deployment

```bash
cp .env.example .env
# Optional: edit .env to add LLM_API_KEY
docker compose up --build
```

- **FastAPI Backend:** `http://localhost:8000`
- **Streamlit UI:** `http://localhost:8501`
- Persisted FAISS indexes are stored in `./data`, and Hugging Face model weights are cached in the `hf_cache` volume.

## API Examples (`curl`)

### Health Check

```bash
curl -s http://localhost:8000/health | jq
```

### Ingest a Document (PDF, Markdown, or TXT)

```bash
curl -s -X POST http://localhost:8000/ingest \
  -F "file=@README.md" | jq
```

### Query the Index

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does Reciprocal Rank Fusion combine rankings?",
    "top_k": 5,
    "mode": "hybrid",
    "use_reranker": true
  }' | jq
```

## Retrieval Evaluation Benchmark

Run the automated evaluation benchmark over `eval/dataset.json` (14 EN/RU technical passages and 18 queries):

```bash
python eval/benchmark.py
```

The script downloads/warms the multilingual models, evaluates all four retrieval configurations (`BM25 only`, `Dense only`, `Hybrid RRF`, `Hybrid RRF + Reranker`), prints a Markdown table to stdout, and saves the full report to `eval/results.md`.

### Benchmark Results

Measured locally on CPU using the built-in compact **14-passage / 18-query** bilingual (**EN/RU**) evaluation dataset (`eval/dataset.json`), after model warmup. Reproduce these numbers and regenerate `eval/results.md` with:

```bash
python eval/benchmark.py
```

| Configuration | Hit Rate@3 | MRR@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| BM25 only | 100.0% | 0.9722 | 0.13 |
| Dense only | 100.0% | 0.9444 | 13.43 |
| Hybrid RRF | 100.0% | 0.9722 | 14.38 |
| Hybrid RRF + Reranker | 100.0% | 1.0000 | 457.87 |

> Note: Because the built-in benchmark runs on a compact 14-passage / 18-query synthetic corpus, Hit Rate@3 reaches 100% across configurations while `MRR@5` highlights ranking improvements from Cross-Encoder reranking. Re-run `python eval/benchmark.py` whenever you update `eval/dataset.json`, chunking settings, or models.

## Testing & Linting

All unit and API tests mock heavy Hugging Face weights so they execute in seconds without network access:

```bash
ruff check .
pytest
```
