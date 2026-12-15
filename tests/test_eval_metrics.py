"""Unit tests for evaluation metrics and benchmark dataset validity."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.benchmark import (
    ConfigResult,
    compute_hit_rate_at_k,
    compute_mrr_at_k,
    format_markdown_table,
    load_dataset,
)


def test_hit_rate_and_mrr_metrics_with_deduplication() -> None:
    ranked = ["doc_a", "doc_a", "doc_b", "doc_c", "doc_d"]

    # After deduplication: ["doc_a", "doc_b", "doc_c", "doc_d"] -> doc_c is rank 3.
    assert compute_hit_rate_at_k(ranked, "doc_c", k=3) == 1.0
    assert compute_mrr_at_k(ranked, "doc_c", k=5) == pytest.approx(1.0 / 3.0)
    assert compute_hit_rate_at_k(ranked, "doc_d", k=3) == 0.0
    assert compute_mrr_at_k(ranked, "doc_d", k=5) == pytest.approx(1.0 / 4.0)


def test_eval_dataset_integrity() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "eval" / "dataset.json"
    chunks, queries = load_dataset(dataset_path)

    doc_ids = {chunk.doc_id for chunk in chunks}
    languages_docs = {chunk.metadata["language"] for chunk in chunks}
    languages_queries = {q["language"] for q in queries}

    assert 10 <= len(chunks) <= 15
    assert 15 <= len(queries) <= 20
    assert languages_docs == {"en", "ru"}
    assert languages_queries == {"en", "ru"}
    for query in queries:
        assert query["expected_doc_id"] in doc_ids


def test_format_markdown_table() -> None:
    table = format_markdown_table(
        [
            ConfigResult(
                name="Hybrid RRF",
                hit_rate_at_3=0.8889,
                mrr_at_5=0.8125,
                avg_latency_ms=14.5,
                num_queries=18,
            )
        ]
    )
    assert "| Hybrid RRF | 88.9% | 0.8125 | 14.50 |" in table
