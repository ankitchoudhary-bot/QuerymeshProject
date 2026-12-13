"""OpenAI-compatible chat-completions provider.

Works with any server that speaks `POST {base_url}/chat/completions`
(OpenRouter, OpenAI, Groq, Together, vLLM, Ollama's /v1 endpoint, ...), so
the deployed app does not need a local Ollama. Implements the same `LLM`
protocol as `OllamaLLM`; uses only `httpx`, which is already a dependency.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator

import httpx

from querymesh.llm.base import LLMChunk, LLMConfigurationError, LLMError, LLMResponse

_TIMEOUT_SECONDS = 120.0


def _raise_for_status(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    retryable = resp.status_code == 429 or resp.status_code >= 500
    raise LLMError(
        f"LLM request failed with HTTP {resp.status_code}: {resp.text[:300]}",
        retryable=retryable,
    )


class OpenAICompatibleLLM:
    """LLM provider for any OpenAI-compatible chat-completions API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = _TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,  # injectable for tests
    ) -> None:
        if not model:
            raise LLMConfigurationError("OpenAICompatibleLLM requires a model name")
        if not api_key:
            raise LLMConfigurationError("OpenAICompatibleLLM requires an API key")
        if not base_url:
            raise LLMConfigurationError("OpenAICompatibleLLM requires a base URL")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._timeout = timeout
        self._transport = transport
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    # -- helpers ---------------------------------------------------------
    def _payload(self, prompt: str, stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            # Always send a cap: without it some providers (OpenRouter) assume the
            # model maximum and reject requests your credit balance cannot cover.
            "max_tokens": self.max_tokens,
            "stream": stream,
        }

    def _to_response(self, data: dict) -> LLMResponse:
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            finish_reason=choice.get("finish_reason"),
            raw=data,
        )

    def _chunk_from_line(self, line: str) -> LLMChunk | None:
        line = line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            return None
        body = line[len("data:"):].strip()
        if body == "[DONE]":
            return LLMChunk(text="", model=self.model, is_final=True)
        try:
            data = json.loads(body)
            delta = data["choices"][0].get("delta") or {}
        except (json.JSONDecodeError, KeyError, IndexError):
            return None
        return LLMChunk(text=delta.get("content") or "", model=self.model, raw=data)

    # -- LLM protocol ----------------------------------------------------
    def invoke(self, prompt: str) -> LLMResponse:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers,
                    json=self._payload(prompt, stream=False),
                )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        _raise_for_status(resp)
        return self._to_response(resp.json())

    async def ainvoke(self, prompt: str) -> LLMResponse:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._async_transport()) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers,
                    json=self._payload(prompt, stream=False),
                )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        _raise_for_status(resp)
        return self._to_response(resp.json())

    def stream(self, prompt: str) -> Iterator[LLMChunk]:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=self._headers,
                    json=self._payload(prompt, stream=True),
                ) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                    _raise_for_status(resp)
                    for line in resp.iter_lines():
                        chunk = self._chunk_from_line(line)
                        if chunk is not None:
                            yield chunk
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM streaming request failed: {exc}") from exc

    async def astream(self, prompt: str) -> AsyncIterator[LLMChunk]:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._async_transport()) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=self._headers,
                    json=self._payload(prompt, stream=True),
                ) as resp:
                    if resp.status_code >= 400:
                        await resp.aread()
                    _raise_for_status(resp)
                    async for line in resp.aiter_lines():
                        chunk = self._chunk_from_line(line)
                        if chunk is not None:
                            yield chunk
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM streaming request failed: {exc}") from exc

    def _async_transport(self):
        # httpx.MockTransport serves both sync and async clients; real
        # deployments pass transport=None and httpx builds its own.
        return self._transport if isinstance(self._transport, httpx.MockTransport) else None
