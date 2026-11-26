"""Tests for Problem 4 (prompt_builder): Few-Shot Prompts & Context Budgeting."""

from __future__ import annotations

from cs336_react.types import StepRecord
from tests.adapters import run_build_prompt, run_get_stop_sequences


def test_prompts_stop_sequences():
    react_stops = run_get_stop_sequences("react", 2)
    assert any("Observation 2:" in s for s in react_stops)
    assert any("Observation:" in s for s in react_stops)

    act_stops = run_get_stop_sequences("act_only", 1)
    assert any("Observation 1:" in s for s in act_stops)

    cot_stops = run_get_stop_sequences("cot", 1)
    assert any("Question:" in s or "Claim:" in s for s in cot_stops)


def test_prompts_all_four_modes(fewshot_examples):
    ex = fewshot_examples["hotpot"]
    q = "What is the official motto of Princeton University?"

    p_std = run_build_prompt(q, "standard", ex)
    assert f"Question: {q}" in p_std
    assert p_std.rstrip().endswith("Answer:")
    assert "Thought 1:" not in p_std

    p_cot = run_build_prompt(q, "cot", ex)
    assert f"Question: {q}" in p_cot
    assert "Thought:" in p_cot
    assert p_cot.rstrip().endswith("Thought:")

    p_act = run_build_prompt(q, "act_only", ex)
    assert f"Question: {q}" in p_act
    assert "Action 1:" in p_act
    assert "Thought 1:" not in p_act
    assert p_act.rstrip().endswith("Action 1:")

    p_react = run_build_prompt(q, "react", ex)
    assert f"Question: {q}" in p_react
    assert "Thought 1:" in p_react
    assert "Action 1:" in p_react
    assert "Observation 1:" in p_react
    assert p_react.rstrip().endswith("Thought 1:")


def test_prompts_fever_uses_claim_and_includes_history(fewshot_examples):
    ex = fewshot_examples["fever"]
    history = [
        StepRecord(
            step_idx=1,
            thought="Search for Alan Turing.",
            action="Search[Alan Turing]",
            observation="Alan Turing earned a PhD from Princeton University.",
        )
    ]
    prompt = run_build_prompt(
        "Alan Turing earned his PhD from Yale University.",
        "react",
        ex,
        history=history,
        task="fever",
    )
    assert "Claim: Alan Turing earned his PhD from Yale University." in prompt
    assert "Observation 1: Alan Turing earned a PhD from Princeton University." in prompt
    assert prompt.rstrip().endswith("Thought 2:")


def test_prompts_max_chars_truncation_preserves_question_and_latest_step(fewshot_examples):
    ex = fewshot_examples["hotpot"]
    q = "What is the motto of Princeton?"
    history = [
        StepRecord(
            step_idx=1,
            thought="Search first.",
            action="Search[Alan Turing]",
            observation="X" * 1500,
        ),
        StepRecord(
            step_idx=2,
            thought="Now search Princeton.",
            action="Search[Princeton University]",
            observation="Princeton's motto is Dei Sub Numine Viget.",
        ),
    ]
    prompt = run_build_prompt(q, "react", ex, history=history, max_chars=900)
    assert len(prompt) <= 900
    assert q in prompt
    assert "Dei Sub Numine Viget" in prompt
    assert prompt.rstrip().endswith("Thought 3:")
