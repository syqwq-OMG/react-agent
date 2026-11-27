"""Tests for Problem 6 (hybrid_react_cot_sc): Self-Consistency & Hybrid Agents."""

from __future__ import annotations

import pytest

from react_agent.agent import ReActAgent
from tests.adapters import run_create_wiki_env, run_hybrid_agent, run_self_consistency_vote
from tests.conftest import ScriptedLLM


def test_hybrid_self_consistency_vote():
    winner, ratio = run_self_consistency_vote(
        ["The 1701.", "1701", "1746", "1701!", "1800"]
    )
    assert winner in ("The 1701.", "1701", "1701!")
    assert abs(ratio - 0.6) < 1e-6

    # Deterministic tie-breaking by earliest appearance
    winner_tie, ratio_tie = run_self_consistency_vote(["Princeton", "Yale"])
    assert winner_tie == "Princeton"
    assert abs(ratio_tie - 0.5) < 1e-6

    with pytest.raises(ValueError):
        run_self_consistency_vote(["", "   "])


def test_hybrid_react_to_cot_sc_uses_react_when_finished(full_corpus):
    env = run_create_wiki_env(full_corpus)
    react_llm = ScriptedLLM(["Done immediately.\nAction 1: Finish[1701]"])
    cot_llm = ScriptedLLM([])  # Should never be called!

    react_agent = ReActAgent(react_llm, env, mode="react", max_steps=3)
    cot_agent = ReActAgent(cot_llm, None, mode="cot", temperature=0.7)

    traj = run_hybrid_agent(
        react_agent,
        cot_agent,
        "When was Yale founded?",
        strategy="react_to_cot_sc",
        num_cot_samples=3,
    )
    assert traj.status == "finished"
    assert traj.final_answer == "1701"
    assert traj.metadata.get("strategy_used") == "react"
    assert len(cot_llm.calls) == 0


def test_hybrid_react_to_cot_sc_falls_back_on_max_steps(full_corpus):
    env = run_create_wiki_env(full_corpus)
    react_llm = ScriptedLLM(
        [
            "Search Yale.\nAction 1: Search[Yale University]",
            "Search again.\nAction 2: Search[Princeton University]",
        ],
        default_prompt_tokens=40,
        default_completion_tokens=10,
    )
    cot_llm = ScriptedLLM(
        [
            "Yale was founded in 1701.\nAnswer: 1701",
            "I think 1702.\nAnswer: 1702",
            "Definitely 1701.\nAnswer: 1701",
        ],
        default_prompt_tokens=30,
        default_completion_tokens=15,
    )

    react_agent = ReActAgent(react_llm, env, mode="react", max_steps=2)
    cot_agent = ReActAgent(cot_llm, None, mode="cot", temperature=0.7)

    traj = run_hybrid_agent(
        react_agent,
        cot_agent,
        "When was Yale founded?",
        strategy="react_to_cot_sc",
        num_cot_samples=3,
    )
    assert traj.status == "finished"
    assert traj.final_answer == "1701"
    assert traj.metadata.get("strategy_used") == "cot_sc_fallback"
    # Token accounting must include BOTH phases: (2*40 + 3*30 = 170) prompt, (2*10 + 3*15 = 65) completion
    assert traj.total_prompt_tokens == 170
    assert traj.total_completion_tokens == 65


def test_hybrid_cot_sc_to_react_switches_on_low_agreement(full_corpus):
    env = run_create_wiki_env(full_corpus)
    cot_llm = ScriptedLLM(
        [
            "Maybe 1701.\nAnswer: 1701",
            "Maybe 1746.\nAnswer: 1746",
            "Maybe 1636.\nAnswer: 1636",
        ]
    )
    react_llm = ScriptedLLM(
        [
            "Check Yale.\nAction 1: Search[Yale University]",
            "Found 1701.\nAction 2: Finish[1701]",
        ]
    )
    react_agent = ReActAgent(react_llm, env, mode="react", max_steps=4)
    cot_agent = ReActAgent(cot_llm, None, mode="cot", temperature=0.7)

    traj = run_hybrid_agent(
        react_agent,
        cot_agent,
        "When was Yale founded?",
        strategy="cot_sc_to_react",
        num_cot_samples=3,
        agreement_threshold=0.5,
    )
    assert traj.status == "finished"
    assert traj.final_answer == "1701"
    assert traj.metadata.get("strategy_used") == "react_fallback"
    assert len(cot_llm.calls) == 3
    assert len(react_llm.calls) == 2
