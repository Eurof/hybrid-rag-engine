"""Sparse lexical retrieval using BM25Okapi with multilingual (RU/EN) tokenization."""

from __future__ import annotations

import logging
import re

from rank_bm25 import BM25Okapi

from src.schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize multilingual text (Cyrillic, Latin, digits) into normalized terms."""
    normalized = text.lower().replace("ё", "е")
    return _TOKEN_PATTERN.findall(normalized)


class SparseRetriever:
    """In-memory BM25Okapi retriever supporting Russian and English text."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._token_sets: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        """Return number of indexed chunks."""
        return len(self._chunks)

    def clear(self) -> None:
        """Reset sparse index state."""
        self._chunks = []
        self._tokenized_corpus = []
        self._token_sets = []
        self._bm25 = None

    def index_chunks(self, chunks: list[Chunk]) -> None:
        """Replace the entire BM25 corpus with `chunks`."""
        self.clear()
        if not chunks:
            return

        self._chunks = list(chunks)
        self._tokenized_corpus = [tokenize(chunk.text) for chunk in self._chunks]
        self._token_sets = [set(tokens) for tokens in self._tokenized_corpus]
        # Guard against all-empty token lists which can trigger ZeroDivisionError in BM25Okapi.
        if any(self._tokenized_corpus):
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        logger.debug("Sparse BM25 index built with %d chunks", len(self._chunks))

    def add_chunks(self, chunks: list[Chunk], replace_existing_doc: bool = True) -> None:
        """Add chunks to the BM25 index, optionally replacing existing `doc_id` entries."""
        if not chunks:
            return

        if replace_existing_doc and self._chunks:
            incoming_doc_ids = {chunk.doc_id for chunk in chunks}
            surviving = [c for c in self._chunks if c.doc_id not in incoming_doc_ids]
            updated = [*surviving, *chunks]
        else:
            updated = [*self._chunks, *chunks]
        self.index_chunks(updated)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Search chunks using BM25Okapi and return ranked lexical matches."""
        if not self._chunks or self._bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        raw_scores = self._bm25.get_scores(query_tokens)

        scored_candidates: list[tuple[float, int, int]] = []
        for idx, score in enumerate(raw_scores):
            overlap = len(query_token_set & self._token_sets[idx])
            float_score = float(score)
            # Keep strictly positive scores or exact lexical overlaps (handles small N <= 2 corpora
            # where BM25Okapi IDF becomes 0.0 when df == N/2).
            if float_score > 0.0 or overlap > 0:
                scored_candidates.append((float_score, overlap, idx))

        scored_candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

        results: list[RetrievedChunk] = []
        for rank, (score, _overlap, idx) in enumerate(scored_candidates[:top_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=score,
                    sparse_score=score,
                    rank=rank,
                )
            )
        return results
