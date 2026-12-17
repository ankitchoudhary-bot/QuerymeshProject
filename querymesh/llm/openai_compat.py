"""OpenAI-compatible chat-completions provider.

Works with any server that speaks `POST {base_url}/chat/completions`
(OpenRouter, OpenAI, Groq, Together, vLLM, Ollama's /v1 endpoint, ...), so
the deployed app does not need a local Ollama. Implements the same `LLM`
protocol as `OllamaLLM`; uses only `httpx`, which is already a dependency.

Rate limits: HTTP 429 / 5xx and network errors are retried with backoff
(honouring `Retry-After` / `X-RateLimit-Reset` when the server sends them),
because hosted APIs throttle new accounts to a few requests per minute.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator

import httpx

from querymesh.llm.base import LLMChunk, LLMConfigurationError, LLMError, LLMResponse

_TIMEOUT_SECONDS = 120.0
_MAX_BACKOFF_SECONDS = 30.0


def _is_retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


def _retry_delay(resp: httpx.Response | None, attempt: int) -> float:
    """Seconds to wait before retry number `attempt` (0-based)."""
    if resp is not None:
        retry_after = resp.headers.get("retry-after")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), _MAX_BACKOFF_SECONDS)
            except ValueError:
                pass
        reset = resp.headers.get("x-ratelimit-reset")  # OpenRouter: epoch milliseconds
        if reset:
            try:
                wait = float(reset) / 1000.0 - time.time()
                if 0 < wait <= _MAX_BACKOFF_SECONDS:
                    return wait
            except ValueError:
                pass
    return min(2.0 * (2 ** attempt), _MAX_BACKOFF_SECONDS)


def _status_error(resp: httpx.Response) -> LLMError:
    return LLMError(
        f"LLM request failed with HTTP {resp.status_code}: {resp.text[:300]}",
        retryable=_is_retryable_status(resp.status_code),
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
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,  # injectable for tests
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], object] = asyncio.sleep,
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
        self.max_retries = max_retries
        self._timeout = timeout
        self._transport = transport
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    # -- helpers ---------------------------------------------------------
    @property
    def _url(self) -> str:
        return f"{self.base_url}/chat/completions"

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

    def _async_transport(self):
        # httpx.MockTransport serves both sync and async clients; real
        # deployments pass transport=None and httpx builds its own.
        return self._transport if isinstance(self._transport, httpx.MockTransport) else None

    # -- LLM protocol ----------------------------------------------------
    def invoke(self, prompt: str) -> LLMResponse:
        for attempt in range(self.max_retries + 1):
            resp = None
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    resp = client.post(self._url, headers=self._headers, json=self._payload(prompt, False))
                if resp.status_code < 400:
                    return self._to_response(resp.json())
                err = _status_error(resp)
            except httpx.HTTPError as exc:
                err = LLMError(f"LLM request failed: {exc}")
            if not err.retryable or attempt == self.max_retries:
                raise err
            self._sleep(_retry_delay(resp, attempt))
        raise AssertionError("unreachable")

    async def ainvoke(self, prompt: str) -> LLMResponse:
        for attempt in range(self.max_retries + 1):
            resp = None
            try:
                async with httpx.AsyncClient(timeout=self._timeout, transport=self._async_transport()) as client:
                    resp = await client.post(self._url, headers=self._headers, json=self._payload(prompt, False))
                if resp.status_code < 400:
                    return self._to_response(resp.json())
                err = _status_error(resp)
            except httpx.HTTPError as exc:
                err = LLMError(f"LLM request failed: {exc}")
            if not err.retryable or attempt == self.max_retries:
                raise err
            await self._async_sleep(_retry_delay(resp, attempt))
        raise AssertionError("unreachable")

    def stream(self, prompt: str) -> Iterator[LLMChunk]:
        for attempt in range(self.max_retries + 1):
            resp = None
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    with client.stream("POST", self._url, headers=self._headers,
                                       json=self._payload(prompt, True)) as resp:
                        if resp.status_code >= 400:
                            resp.read()
                            err = _status_error(resp)
                        else:
                            for line in resp.iter_lines():
                                chunk = self._chunk_from_line(line)
                                if chunk is not None:
                                    yield chunk
                            return
            except httpx.HTTPError as exc:
                err = LLMError(f"LLM streaming request failed: {exc}")
            # only reachable before any chunk was yielded
            if not err.retryable or attempt == self.max_retries:
                raise err
            self._sleep(_retry_delay(resp, attempt))

    async def astream(self, prompt: str) -> AsyncIterator[LLMChunk]:
        for attempt in range(self.max_retries + 1):
            resp = None
            try:
                async with httpx.AsyncClient(timeout=self._timeout, transport=self._async_transport()) as client:
                    async with client.stream("POST", self._url, headers=self._headers,
                                             json=self._payload(prompt, True)) as resp:
                        if resp.status_code >= 400:
                            await resp.aread()
                            err = _status_error(resp)
                        else:
                            async for line in resp.aiter_lines():
                                chunk = self._chunk_from_line(line)
                                if chunk is not None:
                                    yield chunk
                            return
            except httpx.HTTPError as exc:
                err = LLMError(f"LLM streaming request failed: {exc}")
            if not err.retryable or attempt == self.max_retries:
                raise err
            await self._async_sleep(_retry_delay(resp, attempt))
