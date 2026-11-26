"""Shared pytest fixtures and deterministic mock LLM helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from cs336_react.types import GenerationResult

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class RecordedCall:
    prompt: str
    system_prompt: str | None
    stop: list[str] | None
    temperature: float
    max_tokens: int


class ScriptedLLM:
    """Deterministic mock LLM that replays scripted responses and records all calls."""

    def __init__(
        self,
        responses: list[str | GenerationResult],
        *,
        default_prompt_tokens: int = 50,
        default_completion_tokens: int = 20,
        default_latency_s: float = 0.05,
    ) -> None:
        self._responses = list(responses)
        self._cursor = 0
        self.default_prompt_tokens = default_prompt_tokens
        self.default_completion_tokens = default_completion_tokens
        self.default_latency_s = default_latency_s
        self.calls: list[RecordedCall] = []

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        stop: list[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> GenerationResult:
        self.calls.append(
            RecordedCall(
                prompt=prompt,
                system_prompt=system_prompt,
                stop=stop,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        if self._cursor >= len(self._responses):
            raise AssertionError(
                f"ScriptedLLM ran out of responses on call #{self._cursor + 1}."
            )
        item = self._responses[self._cursor]
        self._cursor += 1
        if isinstance(item, GenerationResult):
            return item
        return GenerationResult(
            text=item,
            prompt_tokens=self.default_prompt_tokens,
            completion_tokens=self.default_completion_tokens,
            finish_reason="stop",
            latency_s=self.default_latency_s,
        )


@pytest.fixture(scope="session")
def full_corpus() -> dict[str, str]:
    with (DATA_DIR / "wiki_corpus.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def fewshot_examples() -> dict[str, list[dict[str, Any]]]:
    with (DATA_DIR / "fewshot_examples.json").open("r", encoding="utf-8") as f:
        return json.load(f)
