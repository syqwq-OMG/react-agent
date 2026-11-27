"""Problem 3 (llm_client): Raw OpenAI-Compatible HTTP Client (No Frameworks)."""

from __future__ import annotations

import httpx

from react_agent.types import GenerationResult

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails permanently."""


class OpenAICompatibleClient:
    """Minimal HTTP client targeting OpenAI-compatible `/chat/completions` APIs.

    Implemented directly over `httpx` without any agent framework or LLM SDK.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        base_backoff: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self._transport = transport
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_requests: int = 0

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        stop: list[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> GenerationResult:
        """Send a chat completion request with exponential-backoff retries.

        See handout Problem 3 for exact payload format, retry policy, and token tracking.
        """
        raise NotImplementedError(
            "Implement OpenAICompatibleClient.generate (Problem 3: llm_client)"
        )
