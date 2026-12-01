"""CLI for the training-objectives agent.

Usage:
    pixi run objectives athletes/example.json
    pixi run objectives athletes/example.json --json     # raw JSON output
    pixi run objectives athletes/example.json --model qwen3.8:27b

Reads a rider profile (JSON), asks the agent to decide which training
stimuli to work on, and prints the result as markdown (or raw JSON with
``--json``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agents.training_objectives_agent import (  # noqa: E402
    AthleteProfile,
    build_agent,
    plan_objectives,
)


def load_profile(path: str) -> AthleteProfile:
    text = Path(path).read_text(encoding="utf-8")
    try:
        return AthleteProfile.model_validate_json(text)
    except Exception as e:  # noqa: BLE001 - surface a readable validation message
        print(f"error: could not validate profile {path}:\n{e}", file=sys.stderr)
        raise SystemExit(1)


async def run(path: str, as_json: bool, model: str | None) -> None:
    profile = load_profile(path)
    agent = build_agent(model=model)
    print("Thinking… (this can take a minute on a local model)", file=sys.stderr)
    result = await plan_objectives(profile, agent=agent, model=model)
    if as_json:
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    else:
        print(result.to_markdown())


def main() -> None:
    parser = argparse.ArgumentParser(description="Decide training stimuli for a rider profile.")
    parser.add_argument("profile", help="Path to a rider profile JSON file")
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of markdown")
    parser.add_argument("--model", default=None, help="Ollama model override (default: $AGENT_MODEL)")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.profile, args.json, args.model))
    except KeyboardInterrupt:
        print("\ninterrupted.")
        sys.exit(130)
    except Exception as e:  # noqa: BLE001 - surface transport/LLM/parse errors
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
