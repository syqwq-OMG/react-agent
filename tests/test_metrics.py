"""Tests for Problem 8 (metrics_and_eval): Normalization, EM, F1, & Summary."""

from __future__ import annotations

from react_agent.types import StepRecord, Trajectory
from tests.adapters import (
    run_exact_match,
    run_normalize_answer,
    run_summarize_trajectories,
    run_token_f1,
)


def test_metrics_normalize_and_exact_match():
    assert run_normalize_answer("  The  Eiffel Tower! ") == "eiffel tower"
    assert run_normalize_answer("An apple, a day.") == "apple day"
    assert run_exact_match("The five-dollar banknote.", "five dollar banknote") == 0.0
    assert run_exact_match("The Princeton University!", "princeton university") == 1.0


def test_metrics_token_f1():
    assert run_token_f1("Mariner 10 and MESSENGER", "Mariner 10 and MESSENGER") == 1.0
    # Prediction has 2 tokens ("mariner", "10"), gold has 4 ("mariner", "10", "and", "messenger")
    # Precision = 2/2 = 1.0, Recall = 2/4 = 0.5, F1 = 2/3
    f1 = run_token_f1("Mariner 10", "Mariner 10 and MESSENGER")
    assert abs(f1 - (2.0 / 3.0)) < 1e-6

    # HotpotQA yes/no rule: mismatched yes/no gets 0.0 even if overlapping tokens
    assert run_token_f1("yes", "no") == 0.0
    assert run_token_f1("", "") == 1.0
    assert run_token_f1("", "1701") == 0.0


def test_metrics_summarize_trajectories():
    t1 = Trajectory(
        question="Q1",
        mode="react",
        steps=[StepRecord(1, "t", "Finish[1701]", "Episode finished.")],
        final_answer="1701",
        status="finished",
        total_prompt_tokens=100,
        total_completion_tokens=20,
        total_latency_s=0.5,
    )
    t2 = Trajectory(
        question="Q2",
        mode="react",
        steps=[
            StepRecord(1, "t1", "Search[X]", "obs1"),
            StepRecord(2, "t2", "Search[Y]", "obs2"),
        ],
        final_answer=None,
        status="max_steps_exceeded",
        total_prompt_tokens=200,
        total_completion_tokens=40,
        total_latency_s=1.5,
    )
    summary = run_summarize_trajectories([t1, t2], ["1701", "1869"])
    assert summary.num_examples == 2
    assert abs(summary.exact_match - 0.5) < 1e-6
    assert abs(summary.f1 - 0.5) < 1e-6
    assert abs(summary.finish_rate - 0.5) < 1e-6
    assert abs(summary.avg_steps - 1.5) < 1e-6
    assert abs(summary.avg_prompt_tokens - 150.0) < 1e-6
    assert abs(summary.avg_completion_tokens - 30.0) < 1e-6
    assert summary.total_tokens == 360
    assert abs(summary.avg_latency_s - 1.0) < 1e-6
    assert summary.status_counts == {"finished": 1, "max_steps_exceeded": 1}
