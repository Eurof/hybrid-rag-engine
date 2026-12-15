"""Unit tests for RRF fusion math, Dense E5 prefixing/persistence, and Reranker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.schemas import Chunk, RetrievedChunk


class FakeE5Encoder:
    """Deterministic lightweight encoder verifying E5 prefixes without model downloads."""

    def __init__(self) -> None:
        self.seen_inputs: list[str] = []

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.seen_inputs.extend(sentences)
        vectors: list[list[float]] = []
        for text in sentences:
            lower = text.lower()
            v = [
                float("faiss" in lower or "vector" in lower or "вектор" in lower),
                float("bm25" in lower or "кириллиц" in lower or "sparse" in lower),
                float("docker" in lower or "контейнер" in lower),
                0.1,
            ]
            vectors.append(v)
        arr = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.where(norms == 0.0, 1.0, norms)
        return arr


class FakeCrossEncoder:
    """Deterministic fake cross-encoder scoring query-passage word overlap + boosts."""

    def predict(
        self,
        sentences: list[tuple[str, str]],
        show_progress_bar: bool = False,
    ) -> list[float]:
        scores: list[float] = []
        for query, passage in sentences:
            q_words = set(query.lower().split())
            p_words = set(passage.lower().split())
            overlap = float(len(q_words & p_words))
            if "exact_boost" in passage.lower():
                overlap += 10.0
            scores.append(overlap)
        return scores


def _chunk(cid: str, text: str = "sample") -> Chunk:
    return Chunk(
        chunk_id=f"{cid}::chunk_0",
        doc_id=cid,
        source=f"{cid}.md",
        page=None,
        chunk_index=0,
        text=text,
    )


def test_reciprocal_rank_fusion_exact_math() -> None:
    c1, c2, c3 = _chunk("doc_1"), _chunk("doc_2"), _chunk("doc_3")

    dense_results = [
        RetrievedChunk(chunk=c1, score=0.95, dense_score=0.95, rank=1),
        RetrievedChunk(chunk=c2, score=0.80, dense_score=0.80, rank=2),
    ]
    sparse_results = [
        RetrievedChunk(chunk=c2, score=12.4, sparse_score=12.4, rank=1),
        RetrievedChunk(chunk=c3, score=8.1, sparse_score=8.1, rank=2),
    ]

    fused = reciprocal_rank_fusion(dense_results, sparse_results, rrf_k=60, top_k=3)

    # doc_2 appears at dense rank 2 + sparse rank 1 -> 1/62 + 1/61
    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    expected_c1 = 1.0 / 61.0
    expected_c3 = 1.0 / 62.0

    assert [item.chunk.doc_id for item in fused] == ["doc_2", "doc_1", "doc_3"]
    assert fused[0].rrf_score == pytest.approx(expected_c2)
    assert fused[0].dense_score == pytest.approx(0.80)
    assert fused[0].sparse_score == pytest.approx(12.4)
    assert fused[1].rrf_score == pytest.approx(expected_c1)
    assert fused[2].rrf_score == pytest.approx(expected_c3)
    assert [item.rank for item in fused] == [1, 2, 3]


def test_dense_retriever_enforces_e5_prefixes_and_persists(tmp_path: Path) -> None:
    encoder = FakeE5Encoder()
    retriever = DenseRetriever(encoder=encoder)
    retriever.add_chunks(
        [
            _chunk("doc_vec", "FAISS vector search with normalized embeddings"),
            _chunk("doc_bm25", "Sparse BM25 кириллица tokenization"),
            _chunk("doc_docker", "Docker container packaging"),
        ]
    )

    assert all(inp.startswith("passage: ") for inp in encoder.seen_inputs)
    encoder.seen_inputs.clear()

    hits = retriever.search("векторный поиск FAISS", top_k=2)
    assert encoder.seen_inputs == ["query: векторный поиск FAISS"]
    assert hits[0].chunk.doc_id == "doc_vec"

    # Persistence roundtrip to disk and reload into a fresh DenseRetriever instance.
    retriever.save(tmp_path)
    reloaded = DenseRetriever(encoder=FakeE5Encoder())
    loaded_chunks = reloaded.load(tmp_path)
    assert len(loaded_chunks) == 3

    reloaded_hits = reloaded.search("Docker container", top_k=1)
    assert reloaded_hits[0].chunk.doc_id == "doc_docker"

    # Replacing an existing doc_id should reconstruct surviving vectors and drop stale chunks.
    reloaded.add_chunks(
        [_chunk("doc_vec", "Replaced docker container passage")],
        replace_existing_doc=True,
    )
    assert reloaded.size == 3
    vec_hits = reloaded.search("FAISS vector search", top_k=3)
    assert vec_hits[0].chunk.doc_id != "doc_vec" or "Replaced" in vec_hits[0].chunk.text


def test_cross_encoder_reranker_reorders_and_preserves_prior_scores() -> None:
    c1 = _chunk("doc_1", "first candidate without boost")
    c2 = _chunk("doc_2", "second candidate with exact_boost signal")

    candidates = [
        RetrievedChunk(chunk=c1, score=0.032, rrf_score=0.032, dense_score=0.9, rank=1),
        RetrievedChunk(chunk=c2, score=0.025, rrf_score=0.025, sparse_score=5.5, rank=2),
    ]

    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    reranked = reranker.rerank("signal query", candidates, top_k=2)

    assert [r.chunk.doc_id for r in reranked] == ["doc_2", "doc_1"]
    assert reranked[0].rank == 1
    assert reranked[0].rerank_score == pytest.approx(11.0)
    assert reranked[0].rrf_score == pytest.approx(0.025)
    assert reranked[0].sparse_score == pytest.approx(5.5)
