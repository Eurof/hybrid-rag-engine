"""FastAPI service exposing Hybrid RAG ingestion, query, and health endpoints."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from src.config import configure_logging, get_settings
from src.generation.llm import LLMGenerationError
from src.pipeline import RAGPipeline
from src.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize settings, logging, and persisted RAG index on application startup."""
    settings = get_settings()
    configure_logging(settings.log_level)

    if not getattr(app.state, "pipeline", None):
        pipeline = RAGPipeline(settings=settings)
        loaded_count = await run_in_threadpool(pipeline.load_index)
        warmup_ms: float | None = None
        if settings.warmup_on_startup:
            warmup_ms = await run_in_threadpool(
                pipeline.warmup_models,
                settings.warmup_reranker,
            )
        else:
            logger.info("Startup model warmup disabled (WARMUP_ON_STARTUP=false)")
        app.state.pipeline = pipeline
        logger.info(
            "Hybrid RAG API ready | chunks=%d | docs=%d | warmup_ms=%s "
            "| reranker_warmed=%s | generation_mode=%s",
            loaded_count,
            pipeline.indexed_documents_count,
            f"{warmup_ms:.2f}" if warmup_ms is not None else "skipped",
            settings.warmup_on_startup and settings.warmup_reranker,
            "generated" if pipeline.llm_client.is_enabled else "retrieval_only",
        )

    yield
    logger.info("Shutting down Hybrid RAG API")


app = FastAPI(
    title="Hybrid RAG Engine",
    version="0.1.0",
    description=(
        "Production-ready multilingual (EN/RU) Hybrid RAG service combining "
        "Dense (multilingual-e5-small + FAISS), Sparse (BM25Okapi), RRF fusion, "
        "Cross-Encoder reranking, and OpenAI-compatible answer generation."
    ),
    lifespan=lifespan,
)


def get_pipeline(request: Request) -> RAGPipeline:
    """FastAPI dependency returning the active `RAGPipeline` instance."""
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized")
    return pipeline


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(pipeline: RAGPipeline = Depends(get_pipeline)) -> HealthResponse:
    """Return service readiness, index statistics, and generation capability."""
    return await run_in_threadpool(pipeline.health)


@app.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
async def ingest_document(
    file: UploadFile = File(..., description="Document to ingest (.pdf, .md, .txt)"),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    """Upload a PDF, Markdown, or TXT document, chunk it, and update the hybrid index."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename")

    content = await file.read()
    try:
        return await run_in_threadpool(
            pipeline.ingest_bytes,
            content,
            file.filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query", response_model=QueryResponse, tags=["retrieval"])
async def query_documents(
    payload: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Retrieve relevant chunks and optionally generate a cited answer."""
    try:
        return await run_in_threadpool(
            pipeline.query,
            payload.query,
            payload.top_k,
            payload.mode,
            payload.use_reranker,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
