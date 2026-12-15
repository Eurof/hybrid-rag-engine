"""Dense vector retrieval using `intfloat/multilingual-e5-small` and FAISS."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from src.schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
FAISS_INDEX_FILENAME = "faiss.index"
CHUNKS_FILENAME = "chunks.json"


class TextEncoder(Protocol):
    """Minimal protocol matching `SentenceTransformer.encode`."""

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Convert embeddings to contiguous float32 vectors with unit L2 norm."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class DenseRetriever:
    """FAISS-backed dense retriever enforcing asymmetric E5 passage/query prefixes."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str = "cpu",
        encoder: TextEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._encoder: TextEncoder | None = encoder
        self._chunks: list[Chunk] = []
        self._index: faiss.IndexFlatIP | None = None

    @property
    def chunks(self) -> list[Chunk]:
        """Return currently indexed chunks in FAISS ID order."""
        return list(self._chunks)

    @property
    def size(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks)

    @staticmethod
    def format_passage(text: str) -> str:
        """Format a document chunk for E5 passage encoding."""
        return f"{PASSAGE_PREFIX}{text}"

    @staticmethod
    def format_query(query: str) -> str:
        """Format a search query for E5 query encoding."""
        return f"{QUERY_PREFIX}{query}"

    def _get_encoder(self) -> TextEncoder:
        """Lazily load SentenceTransformer on first real inference call."""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading dense embedding model '%s' on device '%s'",
                self.model_name,
                self.device,
            )
            self._encoder = SentenceTransformer(self.model_name, device=self.device)
        return self._encoder

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        prefixed = [self.format_passage(text) for text in texts]
        vectors = self._get_encoder().encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _l2_normalize(vectors)

    def _encode_query(self, query: str) -> np.ndarray:
        prefixed = [self.format_query(query)]
        vectors = self._get_encoder().encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _l2_normalize(vectors)

    def warmup(self) -> None:
        """Eagerly load embedding weights and execute a tiny warmup pass."""
        self._encode_query("warmup")

    def clear(self) -> None:
        """Reset the in-memory index and chunks."""
        self._chunks = []
        self._index = None

    def add_chunks(self, chunks: list[Chunk], replace_existing_doc: bool = True) -> None:
        """Add chunks to the FAISS index, optionally replacing chunks with matching `doc_id`."""
        if not chunks:
            return

        surviving_chunks: list[Chunk] = []
        surviving_vectors: list[np.ndarray] = []

        if replace_existing_doc and self._chunks:
            incoming_doc_ids = {chunk.doc_id for chunk in chunks}
            for idx, existing_chunk in enumerate(self._chunks):
                if existing_chunk.doc_id not in incoming_doc_ids:
                    surviving_chunks.append(existing_chunk)
                    if self._index is not None:
                        surviving_vectors.append(self._index.reconstruct(idx))
        elif self._chunks:
            surviving_chunks = list(self._chunks)
            if self._index is not None and self._index.ntotal > 0:
                surviving_vectors.append(self._index.reconstruct_n(0, self._index.ntotal))

        new_vectors = self._encode_passages([chunk.text for chunk in chunks])

        if surviving_vectors:
            if len(surviving_vectors) == 1 and surviving_vectors[0].ndim == 2:
                kept_matrix = surviving_vectors[0]
            else:
                kept_matrix = np.vstack(surviving_vectors).astype(np.float32)
            all_vectors = np.ascontiguousarray(
                np.vstack([kept_matrix, new_vectors]),
                dtype=np.float32,
            )
        else:
            all_vectors = new_vectors

        dim = all_vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(all_vectors)

        self._chunks = [*surviving_chunks, *chunks]
        self._index = index
        logger.debug("Dense index updated: total_chunks=%d, dim=%d", len(self._chunks), dim)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Search the FAISS index with cosine similarity via normalized inner product."""
        if not self._chunks or self._index is None or top_k <= 0 or not query.strip():
            return []

        k = min(top_k, len(self._chunks))
        query_vector = self._encode_query(query)
        scores, indices = self._index.search(query_vector, k)

        results: list[RetrievedChunk] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0], strict=True), start=1):
            if idx < 0 or idx >= len(self._chunks):
                continue
            float_score = float(score)
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=float_score,
                    dense_score=float_score,
                    rank=rank,
                )
            )
        return results

    def save(self, directory: Path) -> None:
        """Persist FAISS index and ordered chunk metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        chunks_path = directory / CHUNKS_FILENAME
        index_path = directory / FAISS_INDEX_FILENAME

        serialized = [chunk.model_dump() for chunk in self._chunks]
        chunks_path.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if self._index is not None and self._chunks:
            faiss.write_index(self._index, str(index_path))
        elif index_path.exists():
            index_path.unlink()

        logger.info("Saved dense index (%d chunks) to '%s'", len(self._chunks), directory)

    def load(self, directory: Path) -> list[Chunk]:
        """Load FAISS index and chunk metadata from disk if present."""
        chunks_path = directory / CHUNKS_FILENAME
        index_path = directory / FAISS_INDEX_FILENAME

        if not chunks_path.exists():
            self.clear()
            logger.info("No persisted chunks found in '%s'; starting with empty index", directory)
            return []

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        loaded_chunks = [Chunk.model_validate(item) for item in raw_chunks]

        if not loaded_chunks:
            self.clear()
            return []

        if index_path.exists():
            loaded_index = faiss.read_index(str(index_path))
            if loaded_index.ntotal == len(loaded_chunks):
                self._chunks = loaded_chunks
                self._index = loaded_index
                logger.info(
                    "Loaded dense index (%d chunks) from '%s'",
                    len(self._chunks),
                    directory,
                )
                return self.chunks

            logger.warning(
                "FAISS index count (%d) differs from chunk count (%d); rebuilding embeddings",
                loaded_index.ntotal,
                len(loaded_chunks),
            )

        self.clear()
        self.add_chunks(loaded_chunks, replace_existing_doc=False)
        return self.chunks
