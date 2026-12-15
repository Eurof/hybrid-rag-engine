"""Document parsing (PDF, Markdown, TXT) and recursive text chunking."""

from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from pathlib import Path

from pypdf import PdfReader

from src.schemas import Chunk

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".markdown"})
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", "")
_PUNCTUATION_SEPARATORS = frozenset({". ", "! ", "? ", "; ", ", "})


def _slice_by_chars(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split an unbreakable string into fixed character windows with overlap."""
    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= text_len:
            break
        start += step
    return chunks


def _split_preserving_separator(text: str, separator: str) -> tuple[list[str], str]:
    """Split text on separator while preserving trailing punctuation where applicable."""
    raw_parts = text.split(separator)
    if separator in _PUNCTUATION_SEPARATORS:
        punct = separator.rstrip()
        parts = [f"{part}{punct}" for part in raw_parts[:-1]]
        parts.append(raw_parts[-1])
        return [p for p in parts if p.strip()], " "
    return [p for p in raw_parts if p.strip()], separator


def recursive_chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Recursively split text into overlapping chunks within `chunk_size` characters.

    Args:
        text: Input document or page text.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Target overlap length between adjacent chunks.
        separators: Ordered hierarchy of separators from coarsest to finest.

    Returns:
        List of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    def _split(segment: str, seps: Sequence[str]) -> list[str]:
        segment = segment.strip()
        if not segment:
            return []
        if len(segment) <= chunk_size:
            return [segment]

        chosen_idx: int | None = None
        for idx, sep in enumerate(seps):
            if sep == "" or sep in segment:
                chosen_idx = idx
                break

        if chosen_idx is None or seps[chosen_idx] == "":
            return _slice_by_chars(segment, chunk_size, chunk_overlap)

        sep = seps[chosen_idx]
        remaining_seps = seps[chosen_idx + 1 :]
        splits, joiner = _split_preserving_separator(segment, sep)

        results: list[str] = []
        current: list[str] = []

        def _flush_current() -> None:
            if current:
                merged = joiner.join(current).strip()
                if merged:
                    results.append(merged)

        for piece in splits:
            if len(piece) > chunk_size:
                _flush_current()
                current = []
                results.extend(_split(piece, remaining_seps))
                continue

            candidate = joiner.join([*current, piece])
            if len(candidate) <= chunk_size:
                current.append(piece)
                continue

            _flush_current()
            # Keep trailing pieces within chunk_overlap that still fit with the new piece.
            while current:
                tail_len = len(joiner.join(current))
                combined_len = len(joiner.join([*current, piece]))
                if tail_len <= chunk_overlap and combined_len <= chunk_size:
                    break
                current.pop(0)
            current.append(piece)

        _flush_current()
        return results

    return _split(cleaned, separators)


def _decode_text_bytes(content: bytes) -> str:
    """Decode UTF-8 (with optional BOM) or fallback gracefully for Cyrillic encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


class DocumentLoader:
    """Loads PDF, Markdown, and TXT files into chunked `Chunk` objects."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def validate_extension(filename: str) -> str:
        """Validate and return the lowercase extension for a supported filename."""
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported file extension '{suffix or '<none>'}'. Supported formats: {allowed}."
            )
        return suffix

    def load_file(self, path: Path, doc_id: str | None = None) -> list[Chunk]:
        """Read a document from disk and split it into chunks."""
        if not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")
        return self.load_bytes(path.read_bytes(), filename=path.name, doc_id=doc_id)

    def load_bytes(
        self,
        content: bytes,
        filename: str,
        doc_id: str | None = None,
    ) -> list[Chunk]:
        """Parse raw file bytes into chunks with provenance metadata."""
        suffix = self.validate_extension(filename)
        safe_name = Path(filename).name
        effective_doc_id = doc_id or safe_name

        pages: list[tuple[int | None, str]]
        if suffix == ".pdf":
            pages = self._extract_pdf_pages(content, safe_name)
        else:
            text = _decode_text_bytes(content)
            pages = [(None, text)]

        chunks: list[Chunk] = []
        chunk_index = 0
        for page_num, page_text in pages:
            text_chunks = recursive_chunk_text(
                page_text,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for chunk_text in text_chunks:
                chunks.append(
                    Chunk(
                        chunk_id=f"{effective_doc_id}::chunk_{chunk_index}",
                        doc_id=effective_doc_id,
                        source=safe_name,
                        page=page_num,
                        chunk_index=chunk_index,
                        text=chunk_text,
                        metadata={"file_type": suffix.lstrip(".")},
                    )
                )
                chunk_index += 1

        logger.info(
            "Loaded '%s' (doc_id=%s) into %d chunks",
            safe_name,
            effective_doc_id,
            len(chunks),
        )
        return chunks

    @staticmethod
    def _extract_pdf_pages(content: bytes, filename: str) -> list[tuple[int | None, str]]:
        """Extract text page-by-page from a PDF byte stream."""
        try:
            reader = PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise ValueError(f"Failed to parse PDF '{filename}': {exc}") from exc

        pages: list[tuple[int | None, str]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append((page_number, extracted))
        return pages
