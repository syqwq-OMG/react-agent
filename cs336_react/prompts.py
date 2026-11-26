"""Problem 4 (prompt_builder): Few-Shot Prompt Construction & Context Management."""

from __future__ import annotations

from typing import Any

from cs336_react.types import PromptMode, StepRecord


def get_stop_sequences(mode: PromptMode, step_idx: int) -> list[str]:
    """Return stop sequences appropriate for the prompting mode and step index.

    For `react` and `act_only`, stop sequences must halt generation immediately
    before the model can hallucinate an `Observation` line.
    For `standard` and `cot`, stop sequences prevent generating a new example.
    """
    raise NotImplementedError("Implement get_stop_sequences (Problem 4: prompt_builder)")


def build_prompt(
    question: str,
    mode: PromptMode,
    examples: list[dict[str, Any]],
    history: list[StepRecord] | None = None,
    *,
    task: str = "hotpot",
    tool_descriptions: str | None = None,
    max_chars: int | None = None,
) -> str:
    """Construct the full prompt for Standard, CoT, Act-Only, or ReAct prompting.

    Args:
        question: The target question (for `hotpot`) or claim (for `fever`).
        mode: One of "standard", "cot", "act_only", "react".
        examples: Few-shot exemplar dictionaries (see `data/fewshot_examples.json`).
        history: Prior `StepRecord` entries for the current episode.
        task: "hotpot" (uses `Question:`) or "fever" (uses `Claim:`).
        tool_descriptions: Optional rendered tool descriptions to include in instructions.
        max_chars: Optional character budget. When exceeded, drop oldest few-shot
            examples first, then truncate older observations while always preserving
            the instruction header, target question, and most recent step.
    """
    raise NotImplementedError("Implement build_prompt (Problem 4: prompt_builder)")
