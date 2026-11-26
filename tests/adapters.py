"""CS336-style adapter hooks connecting the test suite to your implementation.

By default, each adapter forwards directly to the corresponding skeleton class or
function in `cs336_react/`. If you decide to reorganize or rename internal modules,
update the corresponding adapter here so the test suite continues to work.
"""

from __future__ import annotations

from typing import Any, Literal

import httpx

from cs336_react.agent import ReActAgent
from cs336_react.hybrid import HybridReActAgent, HybridStrategy, self_consistency_vote
from cs336_react.llm_client import OpenAICompatibleClient
from cs336_react.metrics import (
    exact_match_score,
    normalize_answer,
    summarize_trajectories,
    token_f1_score,
)
from cs336_react.parser import parse_react_output
from cs336_react.prompts import build_prompt, get_stop_sequences
from cs336_react.tools import CalculatorTool, ToolRegistry, WikiLookupTool, WikiSearchTool
from cs336_react.types import (
    EvalSummary,
    GenerationResult,
    LLMClient,
    ParsedAction,
    PromptMode,
    StepRecord,
    Trajectory,
)
from cs336_react.wiki_env import WikiEnv, split_sentences


# --- Problem 1: wiki_env ---

def run_split_sentences(text: str) -> list[str]:
    return split_sentences(text)


def run_create_wiki_env(
    corpus: dict[str, str],
    max_summary_sentences: int = 5,
) -> WikiEnv:
    return WikiEnv(corpus=corpus, max_summary_sentences=max_summary_sentences)


# --- Problem 2: action_parser ---

def run_parse_react_output(
    text: str,
    *,
    require_thought: bool = False,
) -> ParsedAction:
    return parse_react_output(text, require_thought=require_thought)


# --- Problem 3: llm_client ---

def run_create_llm_client(
    base_url: str,
    api_key: str,
    model: str,
    *,
    timeout: float = 10.0,
    max_retries: int = 3,
    base_backoff: float = 0.0,
    transport: httpx.BaseTransport | None = None,
) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
        max_retries=max_retries,
        base_backoff=base_backoff,
        transport=transport,
    )


def run_llm_generate(
    client: OpenAICompatibleClient,
    prompt: str,
    *,
    system_prompt: str | None = None,
    stop: list[str] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> GenerationResult:
    return client.generate(
        prompt,
        system_prompt=system_prompt,
        stop=stop,
        temperature=temperature,
        max_tokens=max_tokens,
    )


# --- Problem 4: prompt_builder ---

def run_get_stop_sequences(mode: PromptMode, step_idx: int) -> list[str]:
    return get_stop_sequences(mode, step_idx)


def run_build_prompt(
    question: str,
    mode: PromptMode,
    examples: list[dict[str, Any]],
    history: list[StepRecord] | None = None,
    *,
    task: str = "hotpot",
    tool_descriptions: str | None = None,
    max_chars: int | None = None,
) -> str:
    return build_prompt(
        question=question,
        mode=mode,
        examples=examples,
        history=history,
        task=task,
        tool_descriptions=tool_descriptions,
        max_chars=max_chars,
    )


# --- Problem 5: react_agent ---

def run_react_agent(
    llm: LLMClient,
    question: str,
    env: WikiEnv | None = None,
    *,
    mode: PromptMode = "react",
    task: str = "hotpot",
    examples: list[dict[str, Any]] | None = None,
    max_steps: int = 7,
    max_parse_errors: int = 3,
    max_repeat_actions: int = 2,
    max_prompt_chars: int | None = None,
    temperature: float = 0.0,
    tools: ToolRegistry | None = None,
) -> Trajectory:
    agent = ReActAgent(
        llm=llm,
        env=env,
        mode=mode,
        task=task,
        examples=examples,
        max_steps=max_steps,
        max_parse_errors=max_parse_errors,
        max_repeat_actions=max_repeat_actions,
        max_prompt_chars=max_prompt_chars,
        temperature=temperature,
        tools=tools,
    )
    return agent.run(question)


# --- Problem 6: hybrid_react_cot_sc ---

def run_self_consistency_vote(answers: list[str]) -> tuple[str, float]:
    return self_consistency_vote(answers)


def run_hybrid_agent(
    react_agent: ReActAgent,
    cot_agent: ReActAgent,
    question: str,
    *,
    strategy: HybridStrategy = "react_to_cot_sc",
    num_cot_samples: int = 5,
    agreement_threshold: float = 0.5,
) -> Trajectory:
    hybrid = HybridReActAgent(
        react_agent=react_agent,
        cot_agent=cot_agent,
        strategy=strategy,
        num_cot_samples=num_cot_samples,
        agreement_threshold=agreement_threshold,
    )
    return hybrid.run(question)


# --- Problem 7: tool_system ---

def run_create_wiki_tool_registry(
    env: WikiEnv,
    *,
    include_calculator: bool = True,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(WikiSearchTool(env))
    registry.register(WikiLookupTool(env))
    if include_calculator:
        registry.register(CalculatorTool())
    return registry


def run_calculator(expression: str) -> str:
    return CalculatorTool().execute(expression)


# --- Problem 8: metrics_and_eval ---

def run_normalize_answer(text: str) -> str:
    return normalize_answer(text)


def run_exact_match(prediction: str, ground_truth: str) -> float:
    return exact_match_score(prediction, ground_truth)


def run_token_f1(prediction: str, ground_truth: str) -> float:
    return token_f1_score(prediction, ground_truth)


def run_summarize_trajectories(
    trajectories: list[Trajectory],
    ground_truths: list[str],
) -> EvalSummary:
    return summarize_trajectories(trajectories, ground_truths)
