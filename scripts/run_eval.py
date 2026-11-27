"""Problem 8 & 9: CLI Evaluation Harness for Live LLM Experiments.

Usage example:
    export OPENAI_API_KEY="sk-..."
    export OPENAI_BASE_URL="https://api.openai.com/v1"
    export REACT_MODEL="gpt-4o-mini"

    uv run python scripts/run_eval.py \
        --dataset hotpot \
        --mode react \
        --output outputs/hotpot_react.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure repository root is importable when invoked as `python scripts/run_eval.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from react_agent.agent import ReActAgent
from react_agent.hybrid import HybridReActAgent
from react_agent.llm_client import OpenAICompatibleClient
from react_agent.metrics import summarize_trajectories
from react_agent.tools import CalculatorTool, ToolRegistry, WikiLookupTool, WikiSearchTool
from react_agent.types import EvalExample
from react_agent.wiki_env import WikiEnv

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_dataset(name: str) -> list[EvalExample]:
    """Load `hotpot` or `fever` dev split from `data/`."""
    if name == "hotpot":
        path = DATA_DIR / "hotpot_dev.jsonl"
        examples = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                examples.append(
                    EvalExample(
                        example_id=row["id"],
                        question=row["question"],
                        ground_truth=row["answer"],
                        task="hotpot",
                        metadata=row,
                    )
                )
        return examples
    if name == "fever":
        path = DATA_DIR / "fever_dev.jsonl"
        examples = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                examples.append(
                    EvalExample(
                        example_id=row["id"],
                        question=row["claim"],
                        ground_truth=row["label"],
                        task="fever",
                        metadata=row,
                    )
                )
        return examples
    raise ValueError(f"Unknown dataset: {name!r}. Choose 'hotpot' or 'fever'.")


def load_fewshot(task: str) -> list[dict[str, Any]]:
    with (DATA_DIR / "fewshot_examples.json").open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data[task]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ReAct agents on offline benchmarks.")
    parser.add_argument("--dataset", choices=["hotpot", "fever"], default="hotpot")
    parser.add_argument(
        "--mode",
        choices=["standard", "cot", "act_only", "react", "react_to_cot_sc", "cot_sc_to_react"],
        default="react",
    )
    parser.add_argument("--model", default=os.getenv("REACT_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--max-steps", type=int, default=7)
    parser.add_argument("--with-calculator", action="store_true")
    parser.add_argument("--num-cot-samples", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Optionally limit number of examples")
    parser.add_argument("--output", type=Path, default=None, help="JSONL path to log trajectories")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("Error: set OPENAI_API_KEY or pass --api-key.")

    env = WikiEnv.from_json(DATA_DIR / "wiki_corpus.json")
    examples = load_dataset(args.dataset)
    if args.limit is not None:
        examples = examples[: args.limit]
    fewshot = load_fewshot(args.dataset)

    client = OpenAICompatibleClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )

    tools: ToolRegistry | None = None
    if args.with_calculator:
        tools = ToolRegistry()
        tools.register(WikiSearchTool(env))
        tools.register(WikiLookupTool(env))
        tools.register(CalculatorTool())

    if args.mode in ("react_to_cot_sc", "cot_sc_to_react"):
        react_agent = ReActAgent(
            client,
            env,
            mode="react",
            task=args.dataset,
            examples=fewshot,
            max_steps=args.max_steps,
            tools=tools,
        )
        cot_agent = ReActAgent(
            client,
            env=None,
            mode="cot",
            task=args.dataset,
            examples=fewshot,
            temperature=0.7,
        )
        agent: Any = HybridReActAgent(
            react_agent,
            cot_agent,
            strategy=args.mode,
            num_cot_samples=args.num_cot_samples,
        )
    else:
        agent = ReActAgent(
            client,
            env,
            mode=args.mode,
            task=args.dataset,
            examples=fewshot,
            max_steps=args.max_steps,
            tools=tools,
        )

    trajectories = []
    ground_truths = []
    for ex in examples:
        traj = agent.run(ex.question)
        trajectories.append(traj)
        ground_truths.append(ex.ground_truth)
        print(
            f"[{ex.example_id}] status={traj.status} steps={traj.num_steps} "
            f"pred={traj.final_answer!r} gold={ex.ground_truth!r}"
        )

    summary = summarize_trajectories(trajectories, ground_truths)
    print("\n=== Evaluation Summary ===")
    print(json.dumps(asdict(summary), indent=2))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for ex, traj in zip(examples, trajectories, strict=True):
                record = {
                    "id": ex.example_id,
                    "ground_truth": ex.ground_truth,
                    "trajectory": asdict(traj),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Saved trajectories to {args.output}")


if __name__ == "__main__":
    main()
