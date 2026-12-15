"""API integration tests using FastAPI TestClient with mocked ML models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import Settings
from src.generation.llm import LLMClient
from src.pipeline import RAGPipeline
from src.retrieval.dense import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker


class MockEncoder:
    """Fast keyword-based encoder standing in for SentenceTransformer in CI tests."""

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        features = []
        for text in sentences:
            lower = text.lower()
            features.append(
                [
                    float("faiss" in lower or "hybrid" in lower or "гибрид" in lower),
                    float("postgres" in lower or "pgbouncer" in lower or "пул" in lower),
                    float("docker" in lower or "streamlit" in lower),
                    0.05,
                ]
            )
        arr = np.asarray(features, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.where(norms == 0.0, 1.0, norms)
        return arr


class MockCrossEncoder:
    """Fast word-overlap reranker standing in for CrossEncoder in CI tests."""

    def predict(
        self,
        sentences: list[tuple[str, str]],
        show_progress_bar: bool = False,
    ) -> list[float]:
        scores: list[float] = []
        for query, passage in sentences:
            q_tokens = set(query.lower().split())
            p_tokens = set(passage.lower().split())
            scores.append(float(len(q_tokens & p_tokens)))
        return scores


class MockOpenAIClient:
    """Minimal mock mimicking `openai.OpenAI().chat.completions.create`."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def _build_test_pipeline(tmp_path: Path, llm_client: LLMClient | None = None) -> RAGPipeline:
    settings = Settings(
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "index",
        llm_api_key=None,
    )
    return RAGPipeline(
        settings=settings,
        dense_retriever=DenseRetriever(encoder=MockEncoder()),
        reranker=CrossEncoderReranker(model=MockCrossEncoder()),
        llm_client=llm_client or LLMClient(api_key=None),
    )


def test_health_ingest_and_query_retrieval_only_mode(tmp_path: Path) -> None:
    app.state.pipeline = _build_test_pipeline(tmp_path)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["llm_enabled"] is False
        assert health_data["generation_mode"] == "retrieval_only"
        assert health_data["indexed_chunks"] == 0

        # Ingest English and Russian documents.
        en_resp = client.post(
            "/ingest",
            files={"file": ("rag_notes.md", b"Hybrid RAG combines FAISS vector search and BM25.")},
        )
        assert en_resp.status_code == 200
        assert en_resp.json()["chunks_added"] == 1

        ru_text = "Ошибка PostgreSQL пула соединений устраняется через PgBouncer.".encode()
        ru_resp = client.post(
            "/ingest",
            files={"file": ("pg_guide.txt", ru_text)},
        )
        assert ru_resp.status_code == 200
        assert ru_resp.json()["total_chunks"] == 2

        # Test all three retrieval modes in retrieval_only fallback.
        for mode in ("dense", "sparse", "hybrid"):
            query_resp = client.post(
                "/query",
                json={
                    "query": "Как устранить ошибку PostgreSQL PgBouncer?",
                    "top_k": 2,
                    "mode": mode,
                    "use_reranker": mode == "hybrid",
                },
            )
            assert query_resp.status_code == 200
            body = query_resp.json()
            assert body["search_mode"] == mode
            assert body["generation_mode"] == "retrieval_only"
            assert body["answer"] is None
            assert len(body["sources"]) >= 1
            assert body["sources"][0]["source"] == "pg_guide.txt"
            assert body["latency"]["retrieval_ms"] >= 0.0
            assert body["latency"]["generation_ms"] == 0.0
            if mode == "hybrid":
                assert body["sources"][0]["rerank_score"] is not None


def test_query_with_mocked_llm_generation_and_validation_errors(tmp_path: Path) -> None:
    mock_llm = LLMClient(
        api_key="test-key",
        client=MockOpenAIClient("Hybrid search fuses FAISS and BM25 rankings [1]."),
    )
    app.state.pipeline = _build_test_pipeline(tmp_path, llm_client=mock_llm)

    with TestClient(app) as client:
        client.post(
            "/ingest",
            files={"file": ("notes.txt", b"Hybrid search fuses FAISS and BM25 rankings.")},
        )

        # Generated answer check
        resp = client.post(
            "/query",
            json={"query": "How does hybrid search work?", "top_k": 3, "mode": "hybrid"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["generation_mode"] == "generated"
        assert "[1]" in data["answer"]

        # Unsupported file extension -> 400
        bad_file = client.post(
            "/ingest",
            files={"file": ("malware.exe", b"mz")},
        )
        assert bad_file.status_code == 400

        # Empty file -> 400
        empty_file = client.post(
            "/ingest",
            files={"file": ("empty.txt", b"")},
        )
        assert empty_file.status_code == 400


def test_query_returns_502_when_upstream_llm_fails(tmp_path: Path) -> None:
    class FailingOpenAIClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._fail),
            )

        def _fail(self, **kwargs) -> None:
            raise RuntimeError("Upstream provider timeout")

    failing_llm = LLMClient(api_key="test-key", client=FailingOpenAIClient())
    app.state.pipeline = _build_test_pipeline(tmp_path, llm_client=failing_llm)

    with TestClient(app) as client:
        client.post("/ingest", files={"file": ("doc.txt", b"Hybrid RAG test passage.")})
        resp = client.post(
            "/query",
            json={"query": "Hybrid RAG", "top_k": 1, "mode": "sparse", "use_reranker": False},
        )
        assert resp.status_code == 502
        assert "Upstream provider timeout" in resp.json()["detail"]


def test_lifespan_warms_up_embedder_and_reranker_on_startup(monkeypatch, tmp_path: Path) -> None:
    encoder = MockEncoder()
    reranker_model = MockCrossEncoder()
    encode_calls = 0
    predict_calls = 0

    orig_encode = encoder.encode
    orig_predict = reranker_model.predict

    def tracked_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    def tracked_predict(*args, **kwargs):
        nonlocal predict_calls
        predict_calls += 1
        return orig_predict(*args, **kwargs)

    encoder.encode = tracked_encode
    reranker_model.predict = tracked_predict

    settings = Settings(
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "index",
        warmup_on_startup=True,
        warmup_reranker=True,
    )
    fake_pipeline = RAGPipeline(
        settings=settings,
        dense_retriever=DenseRetriever(encoder=encoder),
        reranker=CrossEncoderReranker(model=reranker_model),
        llm_client=LLMClient(api_key=None),
    )

    monkeypatch.setattr("src.api.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.api.main.RAGPipeline", lambda settings: fake_pipeline)
    app.state.pipeline = None

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert encode_calls == 1
            assert predict_calls == 1
    finally:
        app.state.pipeline = None
