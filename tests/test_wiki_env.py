"""Tests for Problem 1 (wiki_env): Deterministic Local Wikipedia Environment."""

from __future__ import annotations

from tests.adapters import run_create_wiki_env, run_split_sentences


def test_wiki_env_split_sentences_preserves_decimals():
    text = (
        "Mount Everest has an elevation of 8,848.86 meters. "
        "Python 0.9.0 was released in 1991! "
        "Is mercury liquid at room temperature? Yes, it freezes at -38.83 degrees."
    )
    sents = run_split_sentences(text)
    assert len(sents) == 4
    assert "8,848.86" in sents[0]
    assert "0.9.0" in sents[1]
    assert sents[2].endswith("?")
    assert "-38.83" in sents[3]


def test_wiki_env_search_exact_and_case_insensitive(full_corpus):
    env = run_create_wiki_env(full_corpus, max_summary_sentences=5)
    env.reset("Where did Alan Turing earn his PhD?")

    obs = env.search("alan turing")
    assert "Alan Mathison Turing" in obs
    assert "Princeton University" in obs
    # Sentence 6+ (Bletchley Park / ACE / Turing test) must NOT appear in 5-sentence summary
    assert "Automatic Computing Engine" not in obs


def test_wiki_env_search_not_found_returns_similar(full_corpus):
    env = run_create_wiki_env(full_corpus)
    env.reset("What is Mercury?")

    obs = env.search("Mercury")
    assert obs.startswith("Could not find Mercury. Similar:")
    assert "Mercury (planet)" in obs
    assert "Mercury (element)" in obs
    assert "Mercury (mythology)" in obs


def test_wiki_env_lookup_pagination_and_reset(full_corpus):
    env = run_create_wiki_env(full_corpus)
    env.reset("What is Princeton's motto?")

    # Lookup before any Search
    no_page = env.lookup("motto")
    assert "active page" in no_page.lower()

    # Load Princeton University
    env.search("Princeton University")
    # 'Princeton' appears in multiple sentences
    first = env.lookup("Princeton")
    assert first.startswith("(Result 1 / ")
    second = env.lookup("Princeton")
    assert second.startswith("(Result 2 / ")
    assert first != second

    # Switching keyword resets lookup cursor
    motto = env.lookup("motto")
    assert motto.startswith("(Result 1 / 1)")
    assert "Dei Sub Numine Viget" in motto

    # Repeating exhausted keyword returns "No more results."
    assert env.lookup("motto") == "No more results."


def test_wiki_env_step_dispatch_and_finish(full_corpus):
    env = run_create_wiki_env(full_corpus)
    q = env.reset("What is Princeton's motto?", ground_truth="Dei Sub Numine Viget")
    assert q == "What is Princeton's motto?"

    obs1, done1, info1 = env.step("Search[Princeton University]")
    assert not done1
    assert "Princeton University is a private Ivy League" in obs1
    assert env.steps == 1

    obs2, done2, info2 = env.step("Lookup[motto]")
    assert not done2
    assert "Dei Sub Numine Viget" in obs2
    assert env.steps == 2

    obs_bad, done_bad, info_bad = env.step("Teleport[Mars]")
    assert not done_bad
    assert "invalid" in obs_bad.lower()
    assert info_bad.get("invalid_action") is True

    obs3, done3, info3 = env.step("Finish[Dei Sub Numine Viget]")
    assert done3 is True
    assert env.done is True
    assert env.answer == "Dei Sub Numine Viget"
    assert info3["answer"] == "Dei Sub Numine Viget"
