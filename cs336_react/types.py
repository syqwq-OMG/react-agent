"""Shared data structures and protocols for CS336 ReAct Assignment.

This module is provided for you so that all components and unit tests share
consistent, strongly typed interfaces. Do not break existing field names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

PromptMode = Literal["standard", "cot", "act_only", "react"]
TerminationStatus = Literal["finished", "max_steps_exceeded", "parse_error_limit"]


@dataclass
class GenerationResult:
    """Result returned by a single LLM generation call."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    latency_s: float = 0.0


class LLMClient(Protocol):
    """Minimal protocol for any LLM backend (HTTP client or deterministic mock)."""

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        stop: list[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> GenerationResult:
        """Generate a completion for the given prompt."""
        ...


@dataclass
class ParsedAction:
    """Structured output parsed from a single ReAct/Act-only generation step."""

    thought: str | None
    action_name: str
    action_arg: str
    raw_text: str

    @property
    def canonical_action(self) -> str:
        """Return canonical `ActionName[arg]` string."""
        return f"{self.action_name}[{self.action_arg}]"


@dataclass
class StepRecord:
    """Logged trace of one Thought -> Action -> Observation cycle."""

    step_idx: int
    thought: str | None
    action: str | None
    observation: str
    raw_generation: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class Trajectory:
    """Complete execution trace of an agent run on one question or claim."""

    question: str
    mode: str
    steps: list[StepRecord] = field(default_factory=list)
    final_answer: str | None = None
    status: TerminationStatus = "max_steps_exceeded"
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens


@dataclass
class EvalExample:
    """A single benchmark item from HotpotQA or FEVER."""

    example_id: str
    question: str
    ground_truth: str
    task: Literal["hotpot", "fever"] = "hotpot"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSummary:
    """Aggregated evaluation metrics over a dataset split."""

    num_examples: int
    exact_match: float
    f1: float
    finish_rate: float
    avg_steps: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    total_tokens: int
    avg_latency_s: float
    status_counts: dict[str, int] = field(default_factory=dict)
