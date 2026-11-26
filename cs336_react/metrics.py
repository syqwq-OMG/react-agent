"""Problem 8 (metrics_and_eval): HotpotQA / FEVER Normalization, EM, F1, and Summary."""

from __future__ import annotations

from cs336_react.types import EvalSummary, Trajectory


def normalize_answer(text: str) -> str:
    """Normalize an answer string following standard HotpotQA/SQuAD conventions.

    Steps:
      1. Lowercase
      2. Remove punctuation
      3. Remove English articles ('a', 'an', 'the') as standalone words
      4. Collapse and strip whitespace
    """
    raise NotImplementedError("Implement normalize_answer (Problem 8: metrics_and_eval)")


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Return 1.0 if normalized prediction equals normalized ground truth, else 0.0."""
    raise NotImplementedError("Implement exact_match_score (Problem 8: metrics_and_eval)")


def token_f1_score(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between normalized prediction and ground truth.

    Follows HotpotQA conventions:
      - If either normalized string is in {'yes', 'no', 'noanswer'} and they differ, return 0.0.
      - If both are empty, return 1.0; if only one is empty, return 0.0.
      - Otherwise compute precision, recall, and harmonic mean using multiset token overlap.
    """
    raise NotImplementedError("Implement token_f1_score (Problem 8: metrics_and_eval)")


def summarize_trajectories(
    trajectories: list[Trajectory],
    ground_truths: list[str],
) -> EvalSummary:
    """Aggregate EM, F1, finish rate, steps, tokens, latency, and status counts."""
    raise NotImplementedError(
        "Implement summarize_trajectories (Problem 8: metrics_and_eval)"
    )
