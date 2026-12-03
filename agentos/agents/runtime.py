import time
from dataclasses import asdict
from typing import Callable

from agentos.agents.base import LLMProvider, Step
from agentos.schemas.result import validate_result
from agentos.tools.registry import ToolRegistry


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        max_steps: int = 8,
        timeout: float = 60.0,
        max_final_retries: int = 2,
    ):
        self.provider = provider
        self.tools = tools
        self.max_steps = max_steps
        self.timeout = timeout
        self.max_final_retries = max_final_retries
        self.steps: list[Step] = []

    def run(
        self,
        objective: str,
        on_delta: Callable[[str], None] | None = None,
        on_validation_error: Callable[[list[str], bool], None] | None = None,
    ) -> str:
        deadline = time.monotonic() + self.timeout
        final_retries = 0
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
                raw = decision.final_answer or ""
                errors = validate_result(raw)
                if errors:
                    shown = errors[:8]
                    suffix = f" (+{len(errors) - len(shown)} more)" if len(errors) > len(shown) else ""
                    message = "invalid final output: " + "; ".join(shown) + suffix
                    self.steps.append(Step(index, asdict(decision), error=message))
                    if final_retries >= self.max_final_retries:
                        if on_validation_error:
                            on_validation_error(errors, False)
                        raise ValueError(message)
                    if on_validation_error:
                        on_validation_error(errors, True)
                    final_retries += 1
                    feedback = (
                        "Your last final response failed structured-output validation. Errors:\n- "
                        + "\n- ".join(shown)
                        + suffix
                        + "\nReturn only a corrected JSON object matching the required envelope. "
                        "For competitor_research, payload.data.alternatives must contain at least "
                        "five objects with only name, pricing, and evidence (array of URL strings). "
                        "Do not use markdown."
                    )
                    self.steps.append(Step(index, {}, feedback=feedback))
                    continue
                self.steps.append(Step(index, asdict(decision)))
                return raw
            try:
                observation = self.tools.execute(decision.tool_name, decision.arguments)
                self.steps.append(Step(index, asdict(decision), observation=observation))
            except Exception as exc:
                self.steps.append(Step(index, asdict(decision), error=str(exc)))
        raise RuntimeError("agent exceeded step limit")
