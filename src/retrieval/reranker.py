"""Cross-Encoder reranker using `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from src.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderProtocol(Protocol):
    """Minimal protocol matching `sentence_transformers.CrossEncoder.predict`."""

    def predict(
        self,
        sentences: list[tuple[str, str]],
        show_progress_bar: bool = False,
    ) -> Sequence[float]: ...


class CrossEncoderReranker:
    """Re-scores retrieved candidate chunks jointly with the query."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        device: str = "cpu",
        model: CrossEncoderProtocol | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: CrossEncoderProtocol | None = model

    def _get_model(self) -> CrossEncoderProtocol:
        """Lazily load CrossEncoder on first rerank call."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading Cross-Encoder model '%s' on device '%s'",
                self.model_name,
                self.device,
            )
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def warmup(self) -> None:
        """Eagerly load Cross-Encoder weights and execute a tiny warmup pass."""
        self._get_model().predict([("warmup", "warmup")], show_progress_bar=False)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Re-order candidate chunks by Cross-Encoder relevance score."""
        if not candidates or top_k <= 0:
            return []

        pairs = [(query, candidate.chunk.text) for candidate in candidates]
        raw_scores = self._get_model().predict(pairs, show_progress_bar=False)

        scored: list[tuple[float, int, RetrievedChunk]] = []
        for idx, (candidate, raw_score) in enumerate(zip(candidates, raw_scores, strict=True)):
            rerank_score = float(raw_score)
            updated = candidate.model_copy(
                update={
                    "score": rerank_score,
                    "rerank_score": rerank_score,
                }
            )
            scored.append((rerank_score, idx, updated))

        scored.sort(key=lambda item: (-item[0], item[1]))

        return [
            item[2].model_copy(update={"rank": rank})
            for rank, item in enumerate(scored[:top_k], start=1)
        ]
