"""OpenAI-compatible LLM client with grounded citation prompting and fallback."""

from __future__ import annotations

import logging
from typing import Any

from src.schemas import GenerationResult, RetrievedChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise multilingual technical assistant.
Answer the user's question strictly using ONLY the provided numbered context fragments.

Rules:
1. Cite supporting sources inline using exact square-bracket notation such as [1], [2], or [1][3].
2. Every factual claim must be backed by at least one citation from the provided context.
3. Respond in the same language as the user's question (English or Russian).
4. If the provided context does not contain enough information to answer the question,
   state that explicitly and do not fabricate facts or extrapolate beyond the sources."""


class LLMGenerationError(RuntimeError):
    """Raised when an upstream LLM provider call fails."""


class LLMClient:
    """OpenAI-SDK client supporting OpenAI, OpenRouter, Ollama, and retrieval-only fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._client = client

    @property
    def is_enabled(self) -> bool:
        """Return True when an LLM client or API key is configured."""
        return self._client is not None or self.api_key is not None

    def _get_client(self) -> Any:
        if self._client is None:
            if self.api_key is None:
                raise RuntimeError("LLM client requested without a configured LLM_API_KEY")
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
            )
        return self._client

    @staticmethod
    def format_context(contexts: list[RetrievedChunk]) -> str:
        """Format retrieved chunks as numbered citation blocks `[1]`, `[2]`, ..."""
        blocks: list[str] = []
        for idx, item in enumerate(contexts, start=1):
            chunk = item.chunk
            page_str = str(chunk.page) if chunk.page is not None else "N/A"
            header = (
                f"[{idx}] (Source: {chunk.source} | Page: {page_str} | Chunk: {chunk.chunk_index})"
            )
            blocks.append(f"{header}\n{chunk.text}")
        return "\n\n".join(blocks)

    def generate(self, query: str, contexts: list[RetrievedChunk]) -> GenerationResult:
        """Generate a grounded answer with `[n]` citations, or return retrieval-only mode."""
        if not self.is_enabled:
            logger.debug("LLM_API_KEY not configured; returning retrieval_only result")
            return GenerationResult(answer=None, mode="retrieval_only", model=None)

        if not contexts:
            return GenerationResult(
                answer=(
                    "No relevant fragments were found in the indexed documents "
                    "to answer this question."
                ),
                mode="generated",
                model=self.model,
            )

        formatted_context = self.format_context(contexts)
        user_prompt = (
            f"Context fragments:\n{formatted_context}\n\n"
            f"Question: {query}\n\n"
            "Answer with inline citations [1], [2], etc.:"
        )

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content if response.choices else None
            answer_text = content.strip() if content else ""
            if not answer_text:
                raise LLMGenerationError("LLM provider returned an empty completion")
            return GenerationResult(answer=answer_text, mode="generated", model=self.model)
        except LLMGenerationError:
            raise
        except Exception as exc:
            logger.exception("LLM generation failed: %s", exc)
            raise LLMGenerationError(f"LLM generation request failed: {exc}") from exc
