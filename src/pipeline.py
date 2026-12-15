"""Unified RAG pipeline orchestrator with per-stage latency instrumentation."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from time import perf_counter

from src.config import Settings, get_settings
from src.generation.llm import LLMClient
from src.ingestion.loader import DocumentLoader
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import SparseRetriever
from src.schemas import (
    Chunk,
    GenerationResult,
    HealthResponse,
    IngestResponse,
    LatencyMetrics,
    QueryResponse,
    RetrievedChunk,
    SearchMode,
    SourceItem,
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrates document ingestion, hybrid retrieval, reranking, and LLM generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        loader: DocumentLoader | None = None,
        dense_retriever: DenseRetriever | None = None,
        sparse_retriever: SparseRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.loader = loader or DocumentLoader(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.dense_retriever = dense_retriever or DenseRetriever(
            model_name=self.settings.embedding_model_name,
            device=self.settings.embedding_device,
        )
        self.sparse_retriever = sparse_retriever or SparseRetriever()
        self.hybrid_retriever = HybridRetriever(
            dense=self.dense_retriever,
            sparse=self.sparse_retriever,
            rrf_k=self.settings.rrf_k,
        )
        self.reranker = reranker or CrossEncoderReranker(
            model_name=self.settings.reranker_model_name,
            device=self.settings.reranker_device,
        )
        self.llm_client = llm_client or LLMClient(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            timeout_seconds=self.settings.llm_timeout_seconds,
        )
        self._lock = threading.RLock()

    @property
    def indexed_chunks_count(self) -> int:
        """Return total number of chunks currently indexed."""
        with self._lock:
            return self.dense_retriever.size

    @property
    def indexed_documents_count(self) -> int:
        """Return total number of distinct documents currently indexed."""
        with self._lock:
            return len({chunk.doc_id for chunk in self.dense_retriever.chunks})

    def load_index(self) -> int:
        """Load persisted dense index from disk and synchronize BM25 sparse index."""
        with self._lock:
            chunks = self.dense_retriever.load(self.settings.index_dir)
            self.sparse_retriever.index_chunks(chunks)
            return len(chunks)

    def clear_index(self, persist: bool = False) -> None:
        """Clear in-memory indexes and optionally overwrite persisted disk state."""
        with self._lock:
            self.dense_retriever.clear()
            self.sparse_retriever.clear()
            if persist:
                self.dense_retriever.save(self.settings.index_dir)

    def warmup_models(self, include_reranker: bool = True) -> float:
        """Eagerly load and warm embedding and reranker models before serving queries."""
        start = perf_counter()
        logger.info(
            "Warming up retrieval models (embedder='%s', reranker='%s', include_reranker=%s)",
            self.settings.embedding_model_name,
            self.settings.reranker_model_name,
            include_reranker,
        )
        self.dense_retriever.warmup()
        if include_reranker:
            self.reranker.warmup()
        elapsed_ms = round((perf_counter() - start) * 1000.0, 2)
        logger.info("Retrieval models warmed up in %.2f ms", elapsed_ms)
        return elapsed_ms

    def ingest_chunks(
        self,
        chunks: list[Chunk],
        replace_existing_doc: bool = True,
        persist: bool = True,
    ) -> int:
        """Index pre-chunked documents across dense and sparse stores."""
        if not chunks:
            return 0

        with self._lock:
            self.dense_retriever.add_chunks(chunks, replace_existing_doc=replace_existing_doc)
            self.sparse_retriever.add_chunks(chunks, replace_existing_doc=replace_existing_doc)
            if persist:
                self.dense_retriever.save(self.settings.index_dir)
            return self.dense_retriever.size

    def ingest_file(
        self,
        path: Path,
        doc_id: str | None = None,
        persist: bool = True,
    ) -> IngestResponse:
        """Load, chunk, index, and optionally persist a document from disk."""
        start = perf_counter()
        chunks = self.loader.load_file(path, doc_id=doc_id)
        if not chunks:
            raise ValueError(f"No extractable text found in document '{path.name}'")

        total_chunks = self.ingest_chunks(chunks, replace_existing_doc=True, persist=persist)
        elapsed_ms = round((perf_counter() - start) * 1000.0, 2)
        return IngestResponse(
            status="ok",
            filename=path.name,
            doc_id=chunks[0].doc_id,
            chunks_added=len(chunks),
            total_chunks=total_chunks,
            latency_ms=elapsed_ms,
        )

    def ingest_bytes(
        self,
        content: bytes,
        filename: str,
        doc_id: str | None = None,
        persist: bool = True,
    ) -> IngestResponse:
        """Load, chunk, index, and optionally persist an uploaded file payload."""
        if not content:
            raise ValueError(f"Uploaded file '{filename}' is empty")

        start = perf_counter()
        chunks = self.loader.load_bytes(content=content, filename=filename, doc_id=doc_id)
        if not chunks:
            raise ValueError(f"No extractable text found in document '{filename}'")

        total_chunks = self.ingest_chunks(chunks, replace_existing_doc=True, persist=persist)
        elapsed_ms = round((perf_counter() - start) * 1000.0, 2)
        return IngestResponse(
            status="ok",
            filename=Path(filename).name,
            doc_id=chunks[0].doc_id,
            chunks_added=len(chunks),
            total_chunks=total_chunks,
            latency_ms=elapsed_ms,
        )

    def _retrieve_candidates(
        self,
        query_text: str,
        top_k: int,
        mode: SearchMode,
        use_reranker: bool,
    ) -> list[RetrievedChunk]:
        """Run retrieval stage according to mode and reranker candidate budget."""
        candidate_k = (
            max(top_k * self.settings.retrieval_candidate_multiplier, 20)
            if use_reranker
            else top_k
        )

        if mode == "dense":
            return self.dense_retriever.search(query_text, top_k=candidate_k)
        if mode == "sparse":
            return self.sparse_retriever.search(query_text, top_k=candidate_k)
        if mode == "hybrid":
            return self.hybrid_retriever.search(
                query_text,
                top_k=candidate_k,
                candidate_k=max(candidate_k * 2, 20),
            )
        raise ValueError(f"Unsupported search mode: {mode}")

    def query(
        self,
        query_text: str,
        top_k: int | None = None,
        mode: SearchMode = "hybrid",
        use_reranker: bool = True,
        generate_answer: bool = True,
    ) -> QueryResponse:
        """Execute end-to-end retrieval, optional reranking, and optional LLM generation."""
        cleaned_query = query_text.strip()
        if not cleaned_query:
            raise ValueError("Query string must not be empty")

        effective_top_k = top_k if top_k is not None else self.settings.default_top_k
        total_start = perf_counter()

        with self._lock:
            retrieval_start = perf_counter()
            candidates = self._retrieve_candidates(
                query_text=cleaned_query,
                top_k=effective_top_k,
                mode=mode,
                use_reranker=use_reranker,
            )
            retrieval_ms = (perf_counter() - retrieval_start) * 1000.0

        rerank_ms = 0.0
        if use_reranker and candidates:
            rerank_start = perf_counter()
            final_chunks = self.reranker.rerank(
                query=cleaned_query,
                candidates=candidates,
                top_k=effective_top_k,
            )
            rerank_ms = (perf_counter() - rerank_start) * 1000.0
        else:
            final_chunks = candidates[:effective_top_k]

        generation_ms = 0.0
        if generate_answer and self.llm_client.is_enabled:
            gen_start = perf_counter()
            gen_result = self.llm_client.generate(cleaned_query, final_chunks)
            generation_ms = (perf_counter() - gen_start) * 1000.0
        else:
            gen_result = GenerationResult(answer=None, mode="retrieval_only", model=None)

        total_ms = (perf_counter() - total_start) * 1000.0

        sources = [
            SourceItem(
                citation_id=idx,
                chunk_id=item.chunk.chunk_id,
                doc_id=item.chunk.doc_id,
                source=item.chunk.source,
                page=item.chunk.page,
                chunk_index=item.chunk.chunk_index,
                text=item.chunk.text,
                score=round(item.score, 6),
                dense_score=round(item.dense_score, 6) if item.dense_score is not None else None,
                sparse_score=round(item.sparse_score, 6) if item.sparse_score is not None else None,
                rrf_score=round(item.rrf_score, 6) if item.rrf_score is not None else None,
                rerank_score=round(item.rerank_score, 6) if item.rerank_score is not None else None,
            )
            for idx, item in enumerate(final_chunks, start=1)
        ]

        latency = LatencyMetrics(
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
        )

        logger.info(
            "Query completed | mode=%s reranker=%s gen_mode=%s hits=%d total_ms=%.2f",
            mode,
            use_reranker,
            gen_result.mode,
            len(sources),
            latency.total_ms,
        )

        return QueryResponse(
            query=cleaned_query,
            search_mode=mode,
            generation_mode=gen_result.mode,
            use_reranker=use_reranker,
            answer=gen_result.answer,
            sources=sources,
            latency=latency,
        )

    def health(self) -> HealthResponse:
        """Return current service health, index statistics, and active model info."""
        llm_enabled = self.llm_client.is_enabled
        return HealthResponse(
            status="ok",
            indexed_chunks=self.indexed_chunks_count,
            indexed_documents=self.indexed_documents_count,
            llm_enabled=llm_enabled,
            generation_mode="generated" if llm_enabled else "retrieval_only",
            embedding_model=self.settings.embedding_model_name,
            reranker_model=self.settings.reranker_model_name,
        )
