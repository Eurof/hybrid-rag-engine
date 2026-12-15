"""Unit tests for multilingual BM25 sparse retrieval."""

from __future__ import annotations

from src.retrieval.sparse import SparseRetriever, tokenize
from src.schemas import Chunk


def _make_chunk(doc_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::chunk_0",
        doc_id=doc_id,
        source=f"{doc_id}.txt",
        page=None,
        chunk_index=0,
        text=text,
    )


def test_tokenize_handles_cyrillic_latin_and_yo_normalization() -> None:
    tokens = tokenize("Надёжный Hybrid-RAG v2.0: поиск, Чёткий индекс!")
    assert tokens == ["надежный", "hybrid", "rag", "v2", "0", "поиск", "четкий", "индекс"]


def test_sparse_retriever_ranks_multilingual_matches() -> None:
    retriever = SparseRetriever()
    retriever.index_chunks(
        [
            _make_chunk("doc_en", "FAISS IndexFlatIP uses normalized vectors for cosine search."),
            _make_chunk("doc_ru", "Код ошибки ERR_PG_POOL_EXHAUSTED связан с пулом PostgreSQL."),
            _make_chunk("doc_other", "Docker multi-stage builds reduce container image size."),
        ]
    )

    ru_hits = retriever.search("Как исправить ERR_PG_POOL_EXHAUSTED?", top_k=2)
    assert len(ru_hits) == 1
    assert ru_hits[0].chunk.doc_id == "doc_ru"
    assert ru_hits[0].sparse_score is not None and ru_hits[0].sparse_score > 0

    en_hits = retriever.search("FAISS cosine search", top_k=2)
    assert en_hits[0].chunk.doc_id == "doc_en"


def test_sparse_retriever_handles_small_two_doc_corpus_and_replacement() -> None:
    retriever = SparseRetriever()
    # In a 2-doc corpus, BM25Okapi IDF is 0.0 when df == 1; exact token overlap must still match.
    retriever.index_chunks(
        [
            _make_chunk("doc_a", "Alpha unique keyword retrieval"),
            _make_chunk("doc_b", "Beta unrelated sentence"),
        ]
    )

    hits = retriever.search("unique", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "doc_a"

    # Replacing doc_a should overwrite old content instead of duplicating.
    retriever.add_chunks(
        [_make_chunk("doc_a", "Completely replaced gamma content")],
        replace_existing_doc=True,
    )
    assert retriever.size == 2
    assert retriever.search("unique", top_k=2) == []
    gamma_hits = retriever.search("gamma", top_k=2)
    assert len(gamma_hits) == 1
    assert gamma_hits[0].chunk.doc_id == "doc_a"
