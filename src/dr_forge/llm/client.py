"""Anthropic Claude client: K parallel samples, prompt caching, retry/backoff.

The Anthropic Messages API has no ``n`` parameter (unlike OpenAI), so K candidate samples are K
parallel ``messages.create`` calls bounded by a semaphore. The ``anthropic`` SDK is imported lazily
and the underlying client is injectable, so prompt assembly is unit-testable without the package,
a network, or an API key.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Any

from dr_forge.llm.extract import extract_python_blocks

DEFAULT_MODEL = "claude-opus-4-8"


@dataclass(frozen=True)
class LlmReply:
    """One sampled response."""

    text: str
    python_blocks: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _extract_text(resp: Any) -> str:
    """Pull concatenated text from an Anthropic Messages response (tolerant of block shapes)."""
    parts: list[str] = []
    for block in getattr(resp, "content", []) or []:
        text = getattr(block, "text", None)
        if text is None and isinstance(block, dict):
            text = block.get("text")
        if text:
            parts.append(text)
    return "".join(parts)


def _usage_dict(resp: Any) -> dict[str, Any]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return dict(usage) if isinstance(usage, dict) else {}


class ClaudeClient:
    """Async Claude client with K-parallel sampling and prompt caching."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 8192,
        temperature: float = 1.0,
        max_retries: int = 6,
        max_concurrent: int = 16,
        client: Any | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.max_concurrent = max_concurrent
        self._client = client  # inject a fake in tests; real AsyncAnthropic created lazily

    def _ensure_client(self) -> Any:
        if self._client is None:
            import anthropic  # lazy: only needed for real calls

            self._client = anthropic.AsyncAnthropic()
        return self._client

    async def _one(self, system: list[dict[str, Any]], messages: list[dict[str, Any]]) -> LlmReply:
        client = self._ensure_client()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = await client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system,
                    messages=messages,
                )
                text = _extract_text(resp)
                return LlmReply(text=text, python_blocks=extract_python_blocks(text), usage=_usage_dict(resp))
            except Exception as exc:  # noqa: BLE001 - retry any transient API error
                last_exc = exc
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(min(2**attempt + random.random(), 60))
        return LlmReply(text="", error=f"{type(last_exc).__name__}: {last_exc}")

    async def sample_k(
        self, system: list[dict[str, Any]], messages: list[dict[str, Any]], k: int
    ) -> list[LlmReply]:
        """Draw K samples concurrently (bounded by ``max_concurrent``). Never raises; failed samples
        come back with ``.error`` set."""
        sem = asyncio.Semaphore(self.max_concurrent)

        async def _guarded() -> LlmReply:
            async with sem:
                return await self._one(system, messages)

        return list(await asyncio.gather(*[_guarded() for _ in range(k)]))

    def sample_k_sync(
        self, system: list[dict[str, Any]], messages: list[dict[str, Any]], k: int
    ) -> list[LlmReply]:
        """Synchronous wrapper for ``sample_k``."""
        return asyncio.run(self.sample_k(system, messages, k))
