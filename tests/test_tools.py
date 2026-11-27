"""Tests for Problem 7 (tool_system): ToolRegistry & Safe AST CalculatorTool."""

from __future__ import annotations

import pytest

from react_agent.tools import CalculatorTool, ToolRegistry
from tests.adapters import (
    run_calculator,
    run_create_wiki_env,
    run_create_wiki_tool_registry,
    run_react_agent,
)
from tests.conftest import ScriptedLLM


def test_tools_calculator_valid_expressions():
    assert run_calculator("8848.86 - 8611") == "237.86"
    assert run_calculator("1746 - 1701") == "45"
    assert run_calculator("84 + 88") == "172"
    assert run_calculator("sqrt(144) + 3 * (4 + 2)") == "30"
    assert run_calculator("round(10 / 3, 2)") == "3.33"
    assert run_calculator("abs(-15) + max(2, 9)") == "24"


def test_tools_calculator_rejects_unsafe_and_invalid_inputs():
    dangerous_inputs = [
        "__import__('os').system('echo hacked')",
        "open('/etc/passwd').read()",
        "(1).__class__.__mro__",
        "[x for x in range(10)]",
        "1 / 0",
        "9 ** 9 ** 9",
        "unknown_var + 1",
    ]
    for expr in dangerous_inputs:
        out = run_calculator(expr)
        assert out.startswith("Error:"), f"Expected Error for unsafe expr {expr!r}, got {out!r}"


def test_tools_registry_register_duplicate_and_render(full_corpus):
    env = run_create_wiki_env(full_corpus)
    registry = run_create_wiki_tool_registry(env, include_calculator=True)

    desc = registry.render_descriptions()
    assert "Search[" in desc
    assert "Lookup[" in desc
    assert "Calculate[" in desc

    with pytest.raises(ValueError):
        registry.register(CalculatorTool())

    unknown_obs = registry.execute("NonExistentTool", "abc")
    assert "unknown" in unknown_obs.lower() or "error" in unknown_obs.lower()


def test_tools_agent_uses_search_and_calculator_together(full_corpus):
    env = run_create_wiki_env(full_corpus)
    registry = run_create_wiki_tool_registry(env, include_calculator=True)

    llm = ScriptedLLM(
        [
            "Find Mount Everest's elevation.\nAction 1: Search[Mount Everest]",
            "Find K2's elevation.\nAction 2: Search[K2]",
            "Compute the difference.\nAction 3: Calculate[8848.86 - 8611]",
            "The elevation difference is 237.86 meters.\nAction 4: Finish[237.86]",
        ]
    )
    traj = run_react_agent(
        llm,
        "What is the elevation difference in meters between Mount Everest and K2?",
        env=env,
        mode="react",
        tools=registry,
        max_steps=6,
    )
    assert traj.status == "finished"
    assert traj.final_answer == "237.86"
    assert traj.steps[2].observation == "237.86"
    # Tool descriptions should appear in prompt
    assert "Calculate[" in llm.calls[0].prompt
