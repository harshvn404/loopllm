import time
from dataclasses import asdict
from typing import Callable

from agentos.agents.base import LLMProvider, Step
from agentos.tools.registry import ToolRegistry


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        max_steps: int = 8,
        timeout: float = 60.0,
    ):
        self.provider = provider
        self.tools = tools
        self.max_steps = max_steps
        self.timeout = timeout
        self.steps: list[Step] = []

    def run(
        self,
        objective: str,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        deadline = time.monotonic() + self.timeout
        for index in range(self.max_steps):
            if time.monotonic() > deadline:
                raise TimeoutError("agent exceeded time limit")
            try:
                decision = self.provider.decide(
                    objective, self.steps, self.tools, on_delta=on_delta
                )
            except Exception as exc:
                self.steps.append(Step(index, {}, error=f"model error: {exc}"))
                continue
            if decision.kind == "final":
                self.steps.append(Step(index, asdict(decision)))
                return decision.final_answer
            try:
                observation = self.tools.execute(decision.tool_name, decision.arguments)
                self.steps.append(Step(index, asdict(decision), observation=observation))
            except Exception as exc:
                self.steps.append(Step(index, asdict(decision), error=str(exc)))
        raise RuntimeError("agent exceeded step limit")
