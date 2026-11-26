# CS336-Agent Assignment 1: ReAct from Scratch

> **Implementing "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., ICLR 2023) without agent frameworks.**

Read the full assignment specification in [`assignment1_react.pdf`](./assignment1_react.pdf) (Typst source: [`handout/assignment1_react.typ`](./handout/assignment1_react.typ)).

## Rules

- **No agent frameworks** (no LangChain, LangGraph, LlamaIndex, PydanticAI, AutoGen, CrewAI, etc.) and **no high-level LLM SDKs** (use `httpx` directly so you understand HTTP payloads, stop sequences, retries, and token accounting).
- Implement all core components yourself inside `cs336_react/` and connect them in `tests/adapters.py`.

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management:

```bash
uv sync
```

Run the full test suite (all tests run **offline** using deterministic fixtures and mock transports):

```bash
uv run pytest
```

Run tests for an individual problem:

```bash
uv run pytest -k test_wiki_env
uv run pytest -k test_parser
uv run pytest -k test_llm_client
uv run pytest -k test_prompts
uv run pytest -k test_agent
uv run pytest -k test_hybrid
uv run pytest -k test_tools
uv run pytest -k test_metrics
```

## Project Layout

```text
.
├── assignment1_react.pdf        # Full assignment handout
├── handout/assignment1_react.typ
├── cs336_react/                 # Your implementation goes here
│   ├── types.py                 # Provided data models
│   ├── wiki_env.py              # Problem 1: Wikipedia environment
│   ├── parser.py                # Problem 2: ReAct output parser
│   ├── llm_client.py            # Problem 3: Raw OpenAI-compatible httpx client
│   ├── prompts.py               # Problem 4: Few-shot prompt builder & truncation
│   ├── agent.py                 # Problem 5: Core ReAct / Act-Only / CoT loop
│   ├── hybrid.py                # Problem 6: Self-consistency & ReAct <-> CoT-SC
│   ├── tools.py                 # Problem 7: Extensible tool registry & calculator
│   └── metrics.py               # Problem 8: Normalization, EM, F1, reporting
├── data/                        # Deterministic offline corpus & benchmarks
│   ├── wiki_corpus.json
│   ├── hotpot_dev.jsonl
│   ├── fever_dev.jsonl
│   └── fewshot_examples.json
├── scripts/
│   └── run_eval.py              # CLI evaluation harness for live LLM experiments
└── tests/
    ├── adapters.py              # Connect your implementation here (CS336 style)
    └── test_*.py                # Unit and integration tests
```

## Running Live Experiments (Problem 9)

Once your unit tests pass, set any OpenAI-compatible API endpoint (OpenAI, Gemini OpenAI-compat, DeepSeek, local Ollama/vLLM, etc.):

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export REACT_MODEL="gpt-4o-mini"

uv run python scripts/run_eval.py --dataset hotpot --mode react --output outputs/hotpot_react.jsonl
```
