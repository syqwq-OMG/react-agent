"""Problem 7 (tool_system): Extensible Tool Registry & Safe AST Calculator."""

from __future__ import annotations

from typing import Protocol

from cs336_react.wiki_env import WikiEnv


class Tool(Protocol):
    """Minimal framework-free protocol for an external agent tool."""

    name: str
    description: str
    arg_spec: str

    def execute(self, arg: str) -> str:
        """Execute the tool with a single string argument and return an observation."""
        ...


class ToolRegistry:
    """Registry mapping tool names to Tool instances, with prompt schema rendering."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool by `tool.name`. Raise `ValueError` on duplicate names."""
        raise NotImplementedError("Implement ToolRegistry.register (Problem 7: tool_system)")

    def get(self, name: str) -> Tool:
        """Retrieve a registered tool by name. Raise `KeyError` if unknown."""
        raise NotImplementedError("Implement ToolRegistry.get (Problem 7: tool_system)")

    def execute(self, name: str, arg: str) -> str:
        """Dispatch `name[arg]` to the registered tool.

        Must catch unexpected tool errors and return an informative error string
        rather than crashing the agent loop.
        """
        raise NotImplementedError("Implement ToolRegistry.execute (Problem 7: tool_system)")

    def render_descriptions(self) -> str:
        """Render all registered tools for inclusion in the agent system/prompt."""
        raise NotImplementedError(
            "Implement ToolRegistry.render_descriptions (Problem 7: tool_system)"
        )


class CalculatorTool:
    """Safe AST-based arithmetic calculator (strictly NO `eval()` or `exec()`)."""

    name: str = "Calculate"
    description: str = "Evaluate a mathematical expression safely."
    arg_spec: str = "expression"

    def execute(self, arg: str) -> str:
        """Safely parse and evaluate an arithmetic expression via Python's `ast` module.

        Supported:
          - int/float literals
          - unary +, -
          - binary +, -, *, /, //, %, ** (with exponent safety bound |exp| <= 1000)
          - functions: abs, round, sqrt, min, max
        Must reject unsafe constructs (names, attributes, imports, comprehensions, etc.)
        and division by zero by returning an error message string starting with 'Error:'.
        """
        raise NotImplementedError("Implement CalculatorTool.execute (Problem 7: tool_system)")


class WikiSearchTool:
    """Tool wrapper around `WikiEnv.search`."""

    name: str = "Search"
    description: str = "Search Wikipedia for an entity and return its first 5 sentences."
    arg_spec: str = "entity"

    def __init__(self, env: WikiEnv) -> None:
        self.env = env

    def execute(self, arg: str) -> str:
        raise NotImplementedError("Implement WikiSearchTool.execute (Problem 7: tool_system)")


class WikiLookupTool:
    """Tool wrapper around `WikiEnv.lookup`."""

    name: str = "Lookup"
    description: str = "Return the next sentence containing a keyword in the current page."
    arg_spec: str = "keyword"

    def __init__(self, env: WikiEnv) -> None:
        self.env = env

    def execute(self, arg: str) -> str:
        raise NotImplementedError("Implement WikiLookupTool.execute (Problem 7: tool_system)")
