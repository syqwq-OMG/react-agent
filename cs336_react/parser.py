"""Problem 2 (action_parser): Strict & Resilient ReAct Output Parsing."""

from __future__ import annotations

from cs336_react.types import ParsedAction


class ParseError(ValueError):
    """Raised when an LLM output cannot be parsed into a valid ReAct action."""


def parse_react_output(text: str, *, require_thought: bool = False) -> ParsedAction:
    """Parse raw LLM output for a single ReAct (or Act-only) step.

    Requirements (see handout Problem 2):
      1. Truncate any hallucinated `Observation` line and trailing text.
      2. Extract optional `Thought [N]: ...` (supports multiline thoughts).
      3. Extract `Action [N]: ActionName[argument]`, supporting nested brackets
         inside `argument` (e.g. `Search[Mercury [planet]]`).
      4. Strip leading/trailing whitespace on thought, action_name, and action_arg.
      5. Raise `ParseError` if no valid action is found, or if `require_thought=True`
         and thought is absent or empty.
    """
    raise NotImplementedError("Implement parse_react_output (Problem 2: action_parser)")
