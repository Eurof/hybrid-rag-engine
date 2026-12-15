"""Shared Pydantic schemas for documents, retrieval, generation, and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SearchMode = Literal["dense", "sparse", "hybrid"]
GenerationMode = Literal["generated", "retrieval_only"]


class Chunk(BaseModel):
    """A single indexed text chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    source: str
    page: int | None = None
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk along with stage-by-stage relevance scores and rank."""

    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rank: int = 1


class LatencyMetrics(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class GenerationResult(BaseModel):
    """LLM answer generation output or retrieval-only indicator."""

    answer: str | None = None
    mode: GenerationMode
    model: str | None = None


class QueryRequest(BaseModel):
    """Request payload for the `POST /query` endpoint."""

    query: str = Field(..., min_length=1, description="User question in English or Russian")
    top_k: int = Field(default=5, ge=1, le=50)
    mode: SearchMode = "hybrid"
    use_reranker: bool = True


class SourceItem(BaseModel):
    """Serialized source fragment returned in API responses."""

    citation_id: int
    chunk_id: str
    doc_id: str
    source: str
    page: int | None = None
    chunk_index: int
    text: str
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class QueryResponse(BaseModel):
    """Response payload for the `POST /query` endpoint."""

    query: str
    search_mode: SearchMode
    generation_mode: GenerationMode
    use_reranker: bool
    answer: str | None = None
    sources: list[SourceItem]
    latency: LatencyMetrics


class IngestResponse(BaseModel):
    """Response payload for the `POST /ingest` endpoint."""

    status: str
    filename: str
    doc_id: str
    chunks_added: int
    total_chunks: int
    latency_ms: float


class HealthResponse(BaseModel):
    """Response payload for the `GET /health` endpoint."""

    status: str
    indexed_chunks: int
    indexed_documents: int
    llm_enabled: bool
    generation_mode: GenerationMode
    embedding_model: str
    reranker_model: str
