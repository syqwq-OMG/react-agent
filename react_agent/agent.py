"""Problem 5 (react_agent): Core ReAct Execution Loop & Baselines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from react_agent.types import LLMClient, PromptMode, Trajectory
from react_agent.wiki_env import WikiEnv

if TYPE_CHECKING:
    from react_agent.tools import ToolRegistry


class ReActAgent:
    """From-scratch ReAct agent supporting `react`, `act_only`, `cot`, and `standard` modes."""

    def __init__(
        self,
        llm: LLMClient,
        env: WikiEnv | None = None,
        *,
        mode: PromptMode = "react",
        task: str = "hotpot",
        examples: list[dict[str, Any]] | None = None,
        max_steps: int = 7,
        max_parse_errors: int = 3,
        max_repeat_actions: int = 2,
        max_prompt_chars: int | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.llm = llm
        self.env = env
        self.mode = mode
        self.task = task
        self.examples = examples or []
        self.max_steps = max_steps
        self.max_parse_errors = max_parse_errors
        self.max_repeat_actions = max_repeat_actions
        self.max_prompt_chars = max_prompt_chars
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = tools

    def run(self, question: str) -> Trajectory:
        """Run the agent on a single question or claim and return its full Trajectory.

        See handout Problem 5 for:
          - Single-turn execution (`standard`, `cot`)
          - Multi-turn Thought -> Action -> Observation loop (`react`, `act_only`)
          - Prefix prepending before parsing (`Thought {t}:` / `Action {t}:`)
          - Parse-error recovery and `max_parse_errors` termination
          - Repeated-action loop detection (`max_repeat_actions`)
          - ToolRegistry vs. WikiEnv dispatch
          - Token and latency accounting
        """
        raise NotImplementedError("Implement ReActAgent.run (Problem 5: react_agent)")
