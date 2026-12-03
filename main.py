import json
import os
from dataclasses import asdict

from dotenv import load_dotenv

from agentos.agents.base import DeepSeekProvider, LLMProvider, MockProvider
from agentos.agents.runtime import Agent
from agentos.tools.implementations.basic import build_tools

load_dotenv()


def build_provider() -> LLMProvider:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if api_key:
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
        return DeepSeekProvider(api_key=api_key, model=model)
    print("DEEPSEEK_API_KEY not set, using MockProvider")
    return MockProvider()


def emit(chunk: str) -> None:
    print(chunk, end="", flush=True)


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    agent = Agent(build_provider(), build_tools(api_key=api_key))
    try:
        agent.run("what are alternates of linear app?", on_delta=emit)
    finally:
        print()
        for step in agent.steps:
            if step.decision.get("kind") == "final":
                continue
            print(json.dumps(asdict(step)))


if __name__ == "__main__":
    main()
