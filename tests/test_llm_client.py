"""Tests for Problem 3 (llm_client): Raw OpenAI-Compatible HTTP Client."""

from __future__ import annotations

import json

import httpx
import pytest

from cs336_react.llm_client import LLMClientError
from tests.adapters import run_create_llm_client, run_llm_generate


def test_llm_client_request_payload_and_token_accounting():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Search for Turing.\nAction 1: Search[Alan Turing]",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18},
            },
        )

    client = run_create_llm_client(
        base_url="https://api.example.com/v1/",
        api_key="test-secret-key",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )
    res = run_llm_generate(
        client,
        prompt="Question: Who is Turing?\nThought 1:",
        system_prompt="You are a careful ReAct agent.",
        stop=["\nObservation 1:", "\nObservation:"],
        temperature=0.2,
        max_tokens=128,
    )

    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == "https://api.example.com/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer test-secret-key"

    body = json.loads(req.content)
    assert body["model"] == "gpt-4o-mini"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 128
    assert body["stop"] == ["\nObservation 1:", "\nObservation:"]
    assert body["messages"][0] == {"role": "system", "content": "You are a careful ReAct agent."}
    assert body["messages"][1] == {"role": "user", "content": "Question: Who is Turing?\nThought 1:"}

    assert res.text == "Search for Turing.\nAction 1: Search[Alan Turing]"
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 18
    assert res.finish_reason == "stop"
    assert res.latency_s >= 0.0

    assert client.total_prompt_tokens == 120
    assert client.total_completion_tokens == 18
    assert client.total_requests == 1


def test_llm_client_retries_on_transient_errors():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    client = run_create_llm_client(
        base_url="https://api.example.com/v1",
        api_key="k",
        model="m",
        max_retries=3,
        base_backoff=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = run_llm_generate(client, "Hello")
    assert res.text == "OK"
    assert attempts["count"] == 3


def test_llm_client_does_not_retry_client_400_and_raises():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(401, json={"error": "invalid api key"})

    client = run_create_llm_client(
        base_url="https://api.example.com/v1",
        api_key="bad-key",
        model="m",
        max_retries=3,
        base_backoff=0.0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMClientError):
        run_llm_generate(client, "Hello")
    assert attempts["count"] == 1
