"""Hybrid retrieval combining Dense and Sparse rankings via Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass

from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever
from src.schemas import Chunk, RetrievedChunk


@dataclass
class _FusionAccumulator:
    chunk: Chunk
    rrf_score: float = 0.0
    dense_score: float | None = None
    sparse_score: float | None = None


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Merge dense and sparse ranked lists using Reciprocal Rank Fusion (RRF).

    Score formula for each document d:
        RRF(d) = sum_m weight_m / (rrf_k + rank_m(d))
    where `rank_m(d)` is the 1-based position in result list m.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    accumulators: dict[str, _FusionAccumulator] = {}

    for rank, item in enumerate(dense_results, start=1):
        chunk_id = item.chunk.chunk_id
        acc = accumulators.get(chunk_id)
        if acc is None:
            acc = _FusionAccumulator(chunk=item.chunk)
            accumulators[chunk_id] = acc
        acc.rrf_score += dense_weight / (rrf_k + rank)
        acc.dense_score = item.dense_score if item.dense_score is not None else item.score

    for rank, item in enumerate(sparse_results, start=1):
        chunk_id = item.chunk.chunk_id
        acc = accumulators.get(chunk_id)
        if acc is None:
            acc = _FusionAccumulator(chunk=item.chunk)
            accumulators[chunk_id] = acc
        acc.rrf_score += sparse_weight / (rrf_k + rank)
        acc.sparse_score = item.sparse_score if item.sparse_score is not None else item.score

    ordered = sorted(
        accumulators.values(),
        key=lambda acc: (
            -acc.rrf_score,
            -(acc.dense_score if acc.dense_score is not None else float("-inf")),
            -(acc.sparse_score if acc.sparse_score is not None else float("-inf")),
            acc.chunk.chunk_id,
        ),
    )

    if top_k is not None:
        ordered = ordered[: max(0, top_k)]

    return [
        RetrievedChunk(
            chunk=acc.chunk,
            score=acc.rrf_score,
            dense_score=acc.dense_score,
            sparse_score=acc.sparse_score,
            rrf_score=acc.rrf_score,
            rank=rank,
        )
        for rank, acc in enumerate(ordered, start=1)
    ]


class HybridRetriever:
    """Executes Dense + Sparse search and fuses results with Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense and sparse search and merge rankings via RRF."""
        if top_k <= 0 or not query.strip():
            return []

        fetch_k = candidate_k if candidate_k is not None else max(top_k * 2, 20)
        dense_results = self.dense.search(query, top_k=fetch_k)
        sparse_results = self.sparse.search(query, top_k=fetch_k)

        return reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            top_k=top_k,
        )
