"""Tests for Problem 5 (react_agent): Core ReAct Loop, Baselines, & Error Recovery."""

from __future__ import annotations

from tests.adapters import run_create_wiki_env, run_react_agent
from tests.conftest import ScriptedLLM


def test_agent_react_multihop_success(full_corpus, fewshot_examples):
    env = run_create_wiki_env(full_corpus)
    llm = ScriptedLLM(
        [
            "I need to find where Alan Turing earned his PhD.\nAction 1: Search[Alan Turing]",
            "He earned his PhD from Princeton University. Let me search it.\nAction 2: Search[Princeton University]",
            "The motto is not in the first 5 sentences. Let me look up 'motto'.\nAction 3: Lookup[motto]",
            "The official motto is Dei Sub Numine Viget.\nAction 4: Finish[Dei Sub Numine Viget]",
        ]
    )

    traj = run_react_agent(
        llm,
        "What is the official motto of the university where Alan Turing earned his PhD?",
        env=env,
        mode="react",
        examples=fewshot_examples["hotpot"],
        max_steps=7,
    )

    assert traj.status == "finished"
    assert traj.final_answer == "Dei Sub Numine Viget"
    assert traj.num_steps == 4
    assert traj.total_prompt_tokens == 200
    assert traj.total_completion_tokens == 80
    assert len(llm.calls) == 4
    # Verify stop sequences were passed on every ReAct step
    for i, call in enumerate(llm.calls, start=1):
        assert call.stop is not None and len(call.stop) > 0
        assert any("Observation" in s for s in call.stop)
    # Step 2 prompt must include observation from step 1
    assert "Princeton University" in llm.calls[1].prompt
    # Step 4 prompt must include lookup result from step 3
    assert "Dei Sub Numine Viget" in llm.calls[3].prompt


def test_agent_recovers_from_parse_error_and_detects_loop(full_corpus):
    env = run_create_wiki_env(full_corpus)
    llm = ScriptedLLM(
        [
            "Oops I forgot to format an action properly!",
            "Let me search Turing properly.\nAction 2: Search[Alan Turing]",
            "Let me search Turing again.\nAction 3: Search[Alan Turing]",
            "Let me search Turing a third time.\nAction 4: Search[Alan Turing]",
            "Okay I already saw that; finishing.\nAction 5: Finish[Princeton University]",
        ]
    )
    traj = run_react_agent(
        llm,
        "Where did Alan Turing earn his PhD?",
        env=env,
        mode="react",
        max_steps=7,
        max_parse_errors=3,
        max_repeat_actions=2,
    )

    assert traj.status == "finished"
    assert traj.final_answer == "Princeton University"
    assert "format" in traj.steps[0].observation.lower() or "invalid" in traj.steps[0].observation.lower()
    # By the 3rd identical Search[Alan Turing], loop warning should trigger
    assert any(
        "already" in s.observation.lower() or "repeat" in s.observation.lower()
        for s in traj.steps
    )


def test_agent_max_steps_and_parse_error_limits(full_corpus):
    env = run_create_wiki_env(full_corpus)
    llm_max = ScriptedLLM(
        [
            "Try 1.\nAction 1: Search[Alan Turing]",
            "Try 2.\nAction 2: Search[Princeton University]",
        ]
    )
    traj_max = run_react_agent(llm_max, "Question?", env=env, mode="react", max_steps=2)
    assert traj_max.status == "max_steps_exceeded"
    assert traj_max.final_answer is None
    assert traj_max.num_steps == 2

    llm_bad = ScriptedLLM(["garbage 1", "garbage 2"])
    traj_bad = run_react_agent(
        llm_bad,
        "Question?",
        env=env,
        mode="react",
        max_steps=5,
        max_parse_errors=2,
    )
    assert traj_bad.status == "parse_error_limit"
    assert traj_bad.final_answer is None


def test_agent_act_only_and_cot_baselines(full_corpus):
    env = run_create_wiki_env(full_corpus)
    llm_act = ScriptedLLM(
        [
            "Search[Yale University]",
            "Finish[1701]",
        ]
    )
    traj_act = run_react_agent(llm_act, "When was Yale founded?", env=env, mode="act_only")
    assert traj_act.status == "finished"
    assert traj_act.final_answer == "1701"
    assert traj_act.num_steps == 2

    llm_cot = ScriptedLLM(
        ["Yale University was founded in 1701 as the Collegiate School.\nAnswer: 1701"]
    )
    traj_cot = run_react_agent(llm_cot, "When was Yale founded?", env=None, mode="cot")
    assert traj_cot.status == "finished"
    assert traj_cot.final_answer == "1701"
    assert len(llm_cot.calls) == 1
