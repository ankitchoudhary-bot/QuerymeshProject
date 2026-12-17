"""Tests for the OpenAI-compatible LLM provider (httpx MockTransport, no network)."""

from __future__ import annotations

import json

import httpx
import pytest

from querymesh.config import Settings
from querymesh.llm import LLMConfigurationError, LLMError
from querymesh.llm.factory import get_llm
from querymesh.llm.openai_compat import OpenAICompatibleLLM


def _llm(handler) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        model="test-model", api_key="k", base_url="https://example.test/v1",
        max_retries=0,  # these tests check single-call behaviour; retries are tested below
        transport=httpx.MockTransport(handler),
    )


def _ok(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer k"
    assert request.url.path == "/v1/chat/completions"
    assert body["messages"][0]["content"] == "hi"
    assert body["max_tokens"] == 2048  # a cap is always sent
    return httpx.Response(200, json={
        "model": "test-model",
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    })


@pytest.mark.unit
def test_invoke_parses_response() -> None:
    r = _llm(_ok).invoke("hi")
    assert (r.text, r.total_tokens, r.finish_reason) == ("hello", 5, "stop")


@pytest.mark.unit
async def test_ainvoke_parses_response() -> None:
    r = await _llm(_ok).ainvoke("hi")
    assert r.text == "hello"


_SSE = (
    'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
    "data: [DONE]\n\n"
)


@pytest.mark.unit
async def test_astream_yields_deltas_then_final() -> None:
    llm = _llm(lambda req: httpx.Response(200, text=_SSE))
    chunks = [c async for c in llm.astream("hi")]
    assert "".join(c.text for c in chunks) == "Hello"
    assert chunks[-1].is_final and not chunks[0].is_final


@pytest.mark.unit
def test_stream_yields_deltas_then_final() -> None:
    llm = _llm(lambda req: httpx.Response(200, text=_SSE))
    chunks = list(llm.stream("hi"))
    assert "".join(c.text for c in chunks) == "Hello" and chunks[-1].is_final


@pytest.mark.unit
@pytest.mark.parametrize("status,retryable", [(429, True), (503, True), (401, False)])
def test_http_errors_map_to_retryable_flag(status: int, retryable: bool) -> None:
    llm = _llm(lambda req: httpx.Response(status, text="nope"))
    with pytest.raises(LLMError) as exc:
        llm.invoke("hi")
    assert exc.value.retryable is retryable


@pytest.mark.unit
def test_malformed_response_raises() -> None:
    llm = _llm(lambda req: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(LLMError):
        llm.invoke("hi")


@pytest.mark.unit
def test_factory_builds_provider_and_validates_config() -> None:
    s = Settings(LLM_PROVIDER="openai_compatible", LLM_MODEL="m", LLM_API_KEY="k",
                 LLM_BASE_URL="https://example.test/v1", _env_file=None)
    assert isinstance(get_llm(s), OpenAICompatibleLLM)
    bad = Settings(LLM_PROVIDER="openai_compatible", LLM_MODEL="m", _env_file=None)
    with pytest.raises(LLMConfigurationError):
        get_llm(bad)


def _flaky(failures: int, status: int = 429, headers: dict | None = None):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= failures:
            return httpx.Response(status, text="slow down", headers=headers or {})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    return handler, calls


def _retrying_llm(handler, max_retries=3):
    sleeps: list[float] = []

    async def async_sleep(s: float) -> None:
        sleeps.append(s)

    llm = OpenAICompatibleLLM(
        model="m", api_key="k", base_url="https://example.test/v1", max_retries=max_retries,
        transport=httpx.MockTransport(handler), sleep=sleeps.append, async_sleep=async_sleep)
    return llm, sleeps


@pytest.mark.unit
def test_invoke_retries_429_then_succeeds() -> None:
    handler, calls = _flaky(2)
    llm, sleeps = _retrying_llm(handler)
    assert llm.invoke("hi").text == "ok"
    assert calls["n"] == 3 and len(sleeps) == 2


@pytest.mark.unit
async def test_ainvoke_retries_and_honours_retry_after() -> None:
    handler, calls = _flaky(1, headers={"retry-after": "7"})
    llm, sleeps = _retrying_llm(handler)
    assert (await llm.ainvoke("hi")).text == "ok"
    assert sleeps == [7.0]


@pytest.mark.unit
async def test_astream_retries_before_first_chunk() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, text=_SSE)

    llm, _ = _retrying_llm(handler)
    chunks = [c async for c in llm.astream("hi")]
    assert "".join(c.text for c in chunks) == "Hello" and calls["n"] == 2


@pytest.mark.unit
def test_gives_up_after_max_retries_and_stays_retryable() -> None:
    handler, calls = _flaky(99)
    llm, _ = _retrying_llm(handler, max_retries=2)
    with pytest.raises(LLMError) as exc:
        llm.invoke("hi")
    assert calls["n"] == 3 and exc.value.retryable is True


@pytest.mark.unit
def test_does_not_retry_auth_errors() -> None:
    handler, calls = _flaky(99, status=401)
    llm, sleeps = _retrying_llm(handler)
    with pytest.raises(LLMError) as exc:
        llm.invoke("hi")
    assert calls["n"] == 1 and not sleeps and exc.value.retryable is False
