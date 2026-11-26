"""Problem 6 (hybrid_react_cot_sc): Self-Consistency & Hybrid ReAct <-> CoT-SC.

Implements the hybrid switching strategies from Yao et al. (2023), Section 3.3:
  - ReAct -> CoT-SC: fall back to self-consistency CoT when ReAct fails to finish.
  - CoT-SC -> ReAct: fall back to ReAct when CoT-SC majority agreement is too low.
"""

from __future__ import annotations

from typing import Literal

from cs336_react.agent import ReActAgent
from cs336_react.types import Trajectory

HybridStrategy = Literal["react_to_cot_sc", "cot_sc_to_react"]


def self_consistency_vote(answers: list[str]) -> tuple[str, float]:
    """Select the majority answer using HotpotQA answer normalization.

    Returns:
        (winning_answer, agreement_ratio) where agreement_ratio = top_count / num_valid.

    Ties must be broken deterministically by earliest appearance in `answers`.
    Raises `ValueError` if `answers` contains no non-empty strings.
    """
    raise NotImplementedError(
        "Implement self_consistency_vote (Problem 6: hybrid_react_cot_sc)"
    )


class HybridReActAgent:
    """Combines a ReActAgent and a CoT agent via `react_to_cot_sc` or `cot_sc_to_react`."""

    def __init__(
        self,
        react_agent: ReActAgent,
        cot_agent: ReActAgent,
        *,
        strategy: HybridStrategy = "react_to_cot_sc",
        num_cot_samples: int = 5,
        agreement_threshold: float = 0.5,
    ) -> None:
        self.react_agent = react_agent
        self.cot_agent = cot_agent
        self.strategy = strategy
        self.num_cot_samples = num_cot_samples
        self.agreement_threshold = agreement_threshold

    def run(self, question: str) -> Trajectory:
        """Execute the configured hybrid strategy and return a combined Trajectory.

        Must accurately sum `total_prompt_tokens`, `total_completion_tokens`,
        and `total_latency_s` across all invoked phases and record
        `metadata["strategy_used"]`.
        """
        raise NotImplementedError(
            "Implement HybridReActAgent.run (Problem 6: hybrid_react_cot_sc)"
        )
