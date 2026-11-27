"""Tests for Problem 2 (action_parser): Strict & Resilient ReAct Output Parsing."""

from __future__ import annotations

import pytest

from react_agent.parser import ParseError
from tests.adapters import run_parse_react_output


def test_parser_standard_react_step():
    text = (
        "Thought 1: I need to look up Alan Turing to find where he got his PhD.\n"
        "Action 1: Search[Alan Turing]"
    )
    parsed = run_parse_react_output(text, require_thought=True)
    assert parsed.thought == "I need to look up Alan Turing to find where he got his PhD."
    assert parsed.action_name == "Search"
    assert parsed.action_arg == "Alan Turing"
    assert parsed.canonical_action == "Search[Alan Turing]"


def test_parser_multiline_thought_and_nested_brackets():
    text = (
        "Thought 2: First line of reasoning.\n"
        "Second line clarifying entity disambiguation.\n"
        "Action 2: Finish[Yes [confirmed in 1938]]"
    )
    parsed = run_parse_react_output(text, require_thought=True)
    assert "First line of reasoning." in (parsed.thought or "")
    assert "Second line clarifying" in (parsed.thought or "")
    assert parsed.action_name == "Finish"
    assert parsed.action_arg == "Yes [confirmed in 1938]"


def test_parser_truncates_hallucinated_observation():
    text = (
        "Thought 1: Search for Polonium.\n"
        "Action 1: Search[Polonium]\n"
        "Observation 1: Polonium has atomic number 999.\n"
        "Thought 2: Therefore the answer is 999.\n"
        "Action 2: Finish[999]"
    )
    parsed = run_parse_react_output(text, require_thought=True)
    assert parsed.action_name == "Search"
    assert parsed.action_arg == "Polonium"


def test_parser_act_only_mode():
    text = "Action 3: Lookup[motto]"
    parsed = run_parse_react_output(text, require_thought=False)
    assert parsed.thought is None
    assert parsed.action_name == "Lookup"
    assert parsed.action_arg == "motto"

    with pytest.raises(ParseError):
        run_parse_react_output(text, require_thought=True)


def test_parser_raises_on_malformed_output():
    with pytest.raises(ParseError):
        run_parse_react_output("Thought 1: I am confused and forgot to emit an action.")

    with pytest.raises(ParseError):
        run_parse_react_output("Action 1: Search(Alan Turing)")

    with pytest.raises(ParseError):
        run_parse_react_output("Action 1: Search[Unclosed bracket")
