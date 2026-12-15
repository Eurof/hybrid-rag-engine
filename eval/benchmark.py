"""CLI benchmark comparing BM25, Dense E5, Hybrid RRF, and Hybrid RRF + Reranker."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, configure_logging  # noqa: E402
from src.pipeline import RAGPipeline  # noqa: E402
from src.schemas import Chunk, SearchMode  # noqa: E402


@dataclass(frozen=True)
class BenchmarkConfig:
    """Single retrieval configuration under test."""

    name: str
    mode: SearchMode
    use_reranker: bool


@dataclass(frozen=True)
class ConfigResult:
    """Aggregated retrieval quality and latency metrics for one configuration."""

    name: str
    hit_rate_at_3: float
    mrr_at_5: float
    avg_latency_ms: float
    num_queries: int


BENCHMARK_CONFIGS: tuple[BenchmarkConfig, ...] = (
    BenchmarkConfig(name="BM25 only", mode="sparse", use_reranker=False),
    BenchmarkConfig(name="Dense only", mode="dense", use_reranker=False),
    BenchmarkConfig(name="Hybrid RRF", mode="hybrid", use_reranker=False),
    BenchmarkConfig(name="Hybrid RRF + Reranker", mode="hybrid", use_reranker=True),
)


def deduplicate_doc_ids(doc_ids: list[str]) -> list[str]:
    """Preserve first-seen ranking order while deduplicating chunk `doc_id` entries."""
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def compute_hit_rate_at_k(ranked_doc_ids: list[str], expected_doc_id: str, k: int = 3) -> float:
    """Return 1.0 if `expected_doc_id` appears in top-K deduplicated documents, else 0.0."""
    top_docs = deduplicate_doc_ids(ranked_doc_ids)[:k]
    return 1.0 if expected_doc_id in top_docs else 0.0


def compute_mrr_at_k(ranked_doc_ids: list[str], expected_doc_id: str, k: int = 5) -> float:
    """Return reciprocal rank (1/rank) if `expected_doc_id` is in top-K, else 0.0."""
    top_docs = deduplicate_doc_ids(ranked_doc_ids)[:k]
    for rank, doc_id in enumerate(top_docs, start=1):
        if doc_id == expected_doc_id:
            return 1.0 / rank
    return 0.0


def load_dataset(dataset_path: Path) -> tuple[list[Chunk], list[dict[str, str]]]:
    """Load evaluation documents as `Chunk` objects and query definitions."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    documents = payload["documents"]
    queries = payload["queries"]

    chunks = [
        Chunk(
            chunk_id=f"{doc['doc_id']}::chunk_0",
            doc_id=doc["doc_id"],
            source=f"{doc['doc_id']}.txt",
            page=None,
            chunk_index=0,
            text=doc["text"],
            metadata={
                "language": doc.get("language", "unknown"),
                "title": doc.get("title", ""),
            },
        )
        for doc in documents
    ]
    return chunks, queries


def evaluate_configuration(
    pipeline: RAGPipeline,
    config: BenchmarkConfig,
    queries: list[dict[str, str]],
    eval_top_k: int = 5,
) -> ConfigResult:
    """Run all queries for a single benchmark configuration and aggregate metrics."""
    hit_scores: list[float] = []
    mrr_scores: list[float] = []
    latencies_ms: list[float] = []

    for item in queries:
        response = pipeline.query(
            query_text=item["query"],
            top_k=eval_top_k,
            mode=config.mode,
            use_reranker=config.use_reranker,
            generate_answer=False,
        )
        ranked_doc_ids = [src.doc_id for src in response.sources]
        expected = item["expected_doc_id"]

        hit_scores.append(compute_hit_rate_at_k(ranked_doc_ids, expected, k=3))
        mrr_scores.append(compute_mrr_at_k(ranked_doc_ids, expected, k=5))
        latencies_ms.append(response.latency.total_ms)

    count = len(queries)
    return ConfigResult(
        name=config.name,
        hit_rate_at_3=sum(hit_scores) / count if count else 0.0,
        mrr_at_5=sum(mrr_scores) / count if count else 0.0,
        avg_latency_ms=sum(latencies_ms) / count if count else 0.0,
        num_queries=count,
    )


def format_markdown_table(results: list[ConfigResult]) -> str:
    """Format benchmark results into a clean GitHub-flavored Markdown table."""
    lines = [
        "| Configuration | Hit Rate@3 | MRR@5 | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for res in results:
        lines.append(
            f"| {res.name} | {res.hit_rate_at_3 * 100:.1f}% | "
            f"{res.mrr_at_5:.4f} | {res.avg_latency_ms:.2f} |"
        )
    return "\n".join(lines)


def build_results_markdown(
    results: list[ConfigResult],
    num_documents: int,
    num_queries: int,
    settings: Settings,
) -> str:
    """Build full Markdown benchmark report written to `eval/results.md`."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    table = format_markdown_table(results)
    return (
        "# Hybrid RAG Retrieval Benchmark Results\n\n"
        f"- **Timestamp:** {timestamp}\n"
        f"- **Dataset:** {num_documents} multilingual passages (EN/RU), {num_queries} queries\n"
        f"- **Dense Model:** `{settings.embedding_model_name}`\n"
        f"- **Reranker Model:** `{settings.reranker_model_name}`\n"
        f"- **RRF Smoothing (`k`):** {settings.rrf_k}\n\n"
        f"{table}\n"
    )


def run_benchmark(dataset_path: Path, output_path: Path) -> list[ConfigResult]:
    """Execute the full benchmark suite, print results, and save Markdown report."""
    settings = Settings()
    configure_logging("WARNING")

    chunks, queries = load_dataset(dataset_path)
    pipeline = RAGPipeline(settings=settings)
    pipeline.clear_index(persist=False)

    print("Warming up embedding and cross-encoder models...")
    pipeline.warmup_models(include_reranker=True)
    pipeline.ingest_chunks(chunks, replace_existing_doc=False, persist=False)

    # Run one unmeasured warmup query so cold-start caches do not skew configuration #1.
    if queries:
        pipeline.query(
            query_text=queries[0]["query"],
            top_k=5,
            mode="hybrid",
            use_reranker=True,
            generate_answer=False,
        )

    results: list[ConfigResult] = []
    for config in BENCHMARK_CONFIGS:
        result = evaluate_configuration(pipeline=pipeline, config=config, queries=queries)
        results.append(result)

    table = format_markdown_table(results)
    print("\n" + table + "\n")

    report = build_results_markdown(
        results=results,
        num_documents=len(chunks),
        num_queries=len(queries),
        settings=settings,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"Benchmark report saved to {output_path}")
    return results


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the evaluation benchmark."""
    parser = argparse.ArgumentParser(
        description="Evaluate BM25, Dense, Hybrid RRF, and Reranked retrieval pipelines."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "eval" / "dataset.json",
        help="Path to evaluation JSON dataset (default: eval/dataset.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "results.md",
        help="Path to write Markdown results table (default: eval/results.md)",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    run_benchmark(dataset_path=args.dataset, output_path=args.output)


if __name__ == "__main__":
    main()
