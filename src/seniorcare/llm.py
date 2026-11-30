"""Model access. ``ModelClient`` is the seam that tests replace with a fake."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol

import httpx

from .config import Settings

Message = dict[str, str]


class ModelError(RuntimeError):
    """The model backend is unreachable or returned an unusable response."""


class ModelClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def chat(
        self, messages: list[Message], *, max_tokens: int | None = None, temperature: float | None = None
    ) -> AsyncIterator[str]: ...

    async def available_models(self) -> list[str]: ...

    async def close(self) -> None: ...


class OllamaClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        self._http = httpx.AsyncClient(
            base_url=settings.ollama_url,
            timeout=httpx.Timeout(settings.request_timeout_s, connect=5.0),
            transport=transport,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def _post(self, path: str, payload: dict[str, Any], attempts: int = 3) -> dict[str, Any]:
        for attempt in range(1, attempts + 1):
            try:
                response = await self._http.post(path, json=payload)
                response.raise_for_status()
                data: dict[str, Any] = response.json()
                return data
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                client_error = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500
                if client_error or attempt == attempts:
                    raise ModelError(f"Ollama request to {path} failed: {exc}") from exc
                await asyncio.sleep(0.5 * 2 ** (attempt - 1))
        raise ModelError("unreachable")  # pragma: no cover

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        data = await self._post("/api/embed", {"model": self._settings.embed_model, "input": list(texts)})
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelError("Ollama returned an unexpected embedding response")
        return vectors

    async def chat(
        self, messages: list[Message], *, max_tokens: int | None = None, temperature: float | None = None
    ) -> AsyncIterator[str]:
        payload = {
            "model": self._settings.chat_model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self._settings.temperature if temperature is None else temperature,
                "num_ctx": self._settings.num_ctx,
                "num_predict": max_tokens or self._settings.max_output_tokens,
            },
        }
        try:
            async with self._http.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                done = False
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise ModelError(str(event["error"]))
                    token = event.get("message", {}).get("content", "")
                    if token:
                        yield token
                    done = done or bool(event.get("done"))
                if not done:
                    raise ModelError("Ollama closed the stream before finishing")
        except (httpx.HTTPError, ValueError) as exc:
            raise ModelError(f"Ollama chat failed: {exc}") from exc

    async def available_models(self) -> list[str]:
        try:
            response = await self._http.get("/api/tags", timeout=5.0)
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise ModelError(f"Ollama is unreachable: {exc}") from exc
