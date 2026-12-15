"""Unit tests for document ingestion and recursive text chunking."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from src.ingestion.loader import DocumentLoader, recursive_chunk_text


def test_recursive_chunk_text_respects_size_and_overlap() -> None:
    text = (
        "First sentence about hybrid retrieval systems. "
        "Second sentence covering FAISS inner product search. "
        "Third sentence explaining BM25 lexical matching. "
        "Fourth sentence describing Cross-Encoder reranking."
    )
    chunks = recursive_chunk_text(text, chunk_size=100, chunk_overlap=30)

    assert len(chunks) >= 2
    assert all(0 < len(chunk) <= 100 for chunk in chunks)
    # Adjacent chunks should share text when sentence boundaries permit overlap.
    assert "FAISS" in chunks[0] or "BM25" in chunks[1]


def test_recursive_chunk_text_supports_russian_and_long_unbroken_tokens() -> None:
    russian_text = (
        "Гибридный поиск объединяет векторные эмбеддинги и разреженный поиск BM25.\n\n"
        "Реранкинг с помощью Cross-Encoder уточняет порядок наиболее релевантных фрагментов."
    )
    chunks = recursive_chunk_text(russian_text, chunk_size=90, chunk_overlap=15)
    assert len(chunks) == 2
    assert "Гибридный поиск" in chunks[0]
    assert "Cross-Encoder" in chunks[1]

    unbroken = "A" * 125
    char_chunks = recursive_chunk_text(unbroken, chunk_size=50, chunk_overlap=10)
    assert len(char_chunks) == 3
    assert all(len(c) <= 50 for c in char_chunks)


def test_recursive_chunk_text_validates_parameters() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        recursive_chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_chunk_text("hello", chunk_size=50, chunk_overlap=50)
    assert recursive_chunk_text("   \n\t  ") == []


def test_document_loader_txt_and_markdown_metadata() -> None:
    loader = DocumentLoader(chunk_size=120, chunk_overlap=20)
    md_bytes = "# Architecture\n\nСистема поддерживает русский и английский языки.".encode()

    chunks = loader.load_bytes(md_bytes, filename="architecture.md")
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.source == "architecture.md"
    assert chunk.doc_id == "architecture.md"
    assert chunk.page is None
    assert chunk.chunk_index == 0
    assert chunk.metadata["file_type"] == "md"
    assert "русский и английский" in chunk.text


def test_document_loader_rejects_unsupported_extension() -> None:
    loader = DocumentLoader()
    with pytest.raises(ValueError, match="Unsupported file extension"):
        loader.load_bytes(b"binary", filename="archive.zip")


def test_document_loader_pdf_handles_empty_or_valid_pdf() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)

    loader = DocumentLoader()
    # A blank PDF without text layer returns zero chunks cleanly.
    chunks = loader.load_bytes(buf.getvalue(), filename="blank.pdf")
    assert chunks == []
