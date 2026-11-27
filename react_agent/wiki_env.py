"""Problem 1 (wiki_env): Deterministic Local Wikipedia Environment.

Implements the Wikipedia interaction API from Yao et al. (2023), Section 3:
  - Search[entity]
  - Lookup[keyword]
  - Finish[answer]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def split_sentences(text: str) -> list[str]:
    """Split a Wikipedia article string into non-empty sentences.

    Must avoid splitting inside decimal numbers (e.g. '8,848.86', '356.73')
    or version strings (e.g. '0.9.0').
    """
    raise NotImplementedError("Implement split_sentences (Problem 1: wiki_env)")


class WikiEnv:
    """Stateful Wikipedia environment supporting Search, Lookup, and Finish."""

    def __init__(self, corpus: dict[str, str], max_summary_sentences: int = 5) -> None:
        self.corpus = corpus
        self.max_summary_sentences = max_summary_sentences
        self.current_question: str = ""
        self.ground_truth: str | None = None
        self.current_title: str | None = None
        self.current_sentences: list[str] = []
        self.last_lookup_keyword: str | None = None
        self.lookup_matches: list[str] = []
        self.lookup_idx: int = 0
        self.done: bool = False
        self.answer: str | None = None
        self.steps: int = 0

    @classmethod
    def from_json(cls, path: str | Path, max_summary_sentences: int = 5) -> WikiEnv:
        """Load a local Wikipedia corpus JSON mapping title -> article text."""
        with Path(path).open("r", encoding="utf-8") as f:
            corpus = json.load(f)
        return cls(corpus=corpus, max_summary_sentences=max_summary_sentences)

    def reset(self, question: str = "", ground_truth: str | None = None) -> str:
        """Reset episode state for a new question and return the question."""
        raise NotImplementedError("Implement WikiEnv.reset (Problem 1: wiki_env)")

    def search(self, entity: str) -> str:
        """Search for an entity page (case-insensitive exact match).

        If found:
            - Sets current_title and current_sentences.
            - Resets lookup state.
            - Returns the first `max_summary_sentences` sentences joined by a space.
        If not found:
            - Finds up to 5 similar titles from the corpus.
            - Returns: `Could not find {entity}. Similar: {similar_titles}`
        """
        raise NotImplementedError("Implement WikiEnv.search (Problem 1: wiki_env)")

    def lookup(self, keyword: str) -> str:
        """Return the next sentence containing `keyword` in the active page.

        Format: `(Result {k} / {N}) {sentence}` (1-indexed).
        Returns `"Lookup requires an active page. Run Search[entity] first."`
        if no page is currently loaded, and `"No more results."` when exhausted.
        """
        raise NotImplementedError("Implement WikiEnv.lookup (Problem 1: wiki_env)")

    def step(self, action: str) -> tuple[str, bool, dict[str, Any]]:
        """Execute one canonical action string (`Search[...]`, `Lookup[...]`, `Finish[...]`).

        Returns:
            (observation, done, info)
        """
        raise NotImplementedError("Implement WikiEnv.step (Problem 1: wiki_env)")
