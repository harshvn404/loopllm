import json
import time
from copy import deepcopy

import pytest

from agentos.agents.base import Decision, LLMProvider
from agentos.agents.runtime import Agent
from agentos.schemas.result import RESULT_EXAMPLE
from agentos.tools.registry import Tool, ToolRegistry


def valid_result(answer: str = "done") -> str:
    result = deepcopy(RESULT_EXAMPLE)
    result["answer"] = answer
    return json.dumps(result)


class FakeProvider(LLMProvider):
    def __init__(self, decisions, delay: float = 0.0, chunks=None):
        self.decisions = list(decisions)
        self.delay = delay
        self.chunks = chunks or []
        self.histories = []

    def decide(self, objective, history, tools, on_delta=None):
        self.histories.append(list(history))
        if self.delay:
            time.sleep(self.delay)
        for chunk in self.chunks:
            if on_delta:
                on_delta(chunk)
        return self.decisions.pop(0)


def echo_registry(calls: list[str]) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="echo",
            description="Echo a value",
            parameters={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
            fn=lambda value: (calls.append(value), value)[1],
        )
    )
    return registry


def test_tool_then_final():
    calls = []
    final = valid_result("finished")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_name="echo",
                arguments={"value": "hi"},
                tool_call_id="call_1",
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls))

    assert agent.run("say hi") == final
    assert calls == ["hi"]
    assert len(provider.histories) == 2
    first_step = provider.histories[1][0]
    assert first_step.observation == "hi"
    assert first_step.error is None


def test_invalid_arguments_are_reported_without_running_tool():
    calls = []
    final = valid_result("recovered")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_name="echo",
                arguments={},
                tool_call_id="call_1",
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls))

    assert agent.run("call with bad arguments") == final
    assert calls == []
    first_step = provider.histories[1][0]
    assert first_step.error == "missing required argument: value"


def test_unknown_tool_is_reported_to_the_loop():
    final = valid_result("recovered")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_name="nope",
                arguments={},
                tool_call_id="call_1",
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, ToolRegistry())

    assert agent.run("call a missing tool") == final
    first_step = provider.histories[1][0]
    assert first_step.error == "unknown tool: nope"


def test_step_limit_stops_repeated_tool_calls():
    calls = []
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_name="echo",
                arguments={"value": "again"},
                tool_call_id="call_1",
            ),
            Decision(
                kind="tool",
                tool_name="echo",
                arguments={"value": "again"},
                tool_call_id="call_2",
            ),
        ]
    )
    agent = Agent(provider, echo_registry(calls), max_steps=2)

    with pytest.raises(RuntimeError, match="step limit"):
        agent.run("loop forever")

    assert len(agent.steps) == 2
    assert len(provider.histories) == 2
    assert calls == ["again", "again"]


def test_timeout_stops_slow_provider():
    calls = []
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_name="echo",
                arguments={"value": "late"},
                tool_call_id="call_1",
            )
        ],
        delay=0.05,
    )
    agent = Agent(provider, echo_registry(calls), timeout=0.01, max_steps=2)

    with pytest.raises(TimeoutError, match="time limit"):
        agent.run("take too long")

    assert calls == ["late"]


def test_streaming_callback_receives_chunks():
    chunks = []
    final = valid_result("streamed")
    provider = FakeProvider(
        [Decision(kind="final", final_answer=final)],
        chunks=["hello", " world"],
    )
    agent = Agent(provider, ToolRegistry())

    assert agent.run("stream please", on_delta=chunks.append) == final
    assert chunks == ["hello", " world"]
