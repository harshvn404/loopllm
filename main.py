import json
import logging
import os
import sys
from dataclasses import asdict

from dotenv import load_dotenv

from agentos.agents.base import DeepSeekProvider
from agentos.agents.runtime import Agent
from agentos.db.repository import ExecutionStore
from agentos.tools.implementations.basic import build_tools

load_dotenv()


def configure_logging() -> None:
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def build_provider(api_key: str) -> DeepSeekProvider:
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    return DeepSeekProvider(api_key=api_key, model=model)


def emit(chunk: str) -> None:
    print(chunk, end="", file=sys.stderr, flush=True)


def report_validation_error(errors: list[str], retrying: bool) -> None:
    state = "retrying" if retrying else "failed"
    print(f"\n[invalid structured output; {state}]", file=sys.stderr, flush=True)


def log_steps(agent: Agent) -> None:
    print(file=sys.stderr)
    for step in agent.steps:
        if step.decision.get("kind") == "final" and not step.error:
            continue
        print(json.dumps(asdict(step)), file=sys.stderr)


def main() -> None:
    configure_logging()
    if len(sys.argv) < 2:
        raise SystemExit('usage: uv run main.py "objective"')
    objective = " ".join(sys.argv[1:])
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required")
    store = ExecutionStore() if os.environ.get("DATABASE_URL") else None
    agent = Agent(build_provider(api_key), build_tools(api_key=api_key), store=store)
    try:
        result = agent.run(
            objective,
            on_delta=emit,
            on_validation_error=report_validation_error,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
    finally:
        if agent.execution_id:
            print(f"execution_id={agent.execution_id}", file=sys.stderr)
        log_steps(agent)
    print(result)


if __name__ == "__main__":
    main()
