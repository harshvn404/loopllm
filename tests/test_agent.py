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
            Decision(kind="tool", tool_calls=[{"id": "call_1", "name": "echo", "arguments": {"value": "hi"}}]),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls))

    assert agent.run("say hi") == final
    assert calls == ["hi"]
    assert len(provider.histories) == 2
    first_step = provider.histories[1][0]
    assert first_step.tool_results[0]["observation"] == "hi"
    assert "error" not in first_step.tool_results[0]


def test_invalid_arguments_are_reported_without_running_tool():
    calls = []
    final = valid_result("recovered")
    provider = FakeProvider(
        [
            Decision(kind="tool", tool_calls=[{"id": "call_1", "name": "echo", "arguments": {}}]),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls))

    assert agent.run("call with bad arguments") == final
    assert calls == []
    first_step = provider.histories[1][0]
    assert first_step.tool_results[0]["error"] == "missing required argument: value"


def test_unknown_tool_is_reported_to_the_loop():
    final = valid_result("recovered")
    provider = FakeProvider(
        [
            Decision(kind="tool", tool_calls=[{"id": "call_1", "name": "nope", "arguments": {}}]),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, ToolRegistry())

    assert agent.run("call a missing tool") == final
    first_step = provider.histories[1][0]
    assert first_step.tool_results[0]["error"] == "unknown tool: nope"


def test_step_limit_stops_repeated_tool_calls():
    calls = []
    provider = FakeProvider(
        [
            Decision(kind="tool", tool_calls=[{"id": "call_1", "name": "echo", "arguments": {"value": "again"}}]),
            Decision(kind="tool", tool_calls=[{"id": "call_2", "name": "echo", "arguments": {"value": "again"}}]),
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
        [Decision(kind="tool", tool_calls=[{"id": "call_1", "name": "echo", "arguments": {"value": "late"}}])],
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


def test_multiple_tool_calls_in_one_turn():
    calls = []
    final = valid_result("both done")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_calls=[
                    {"id": "call_1", "name": "echo", "arguments": {"value": "a"}},
                    {"id": "call_2", "name": "echo", "arguments": {"value": "b"}},
                ],
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls))

    assert agent.run("do both") == final
    assert calls == ["a", "b"]
    step = provider.histories[1][0]
    assert len(step.tool_results) == 2
    assert step.tool_results[0]["observation"] == "a"
    assert step.tool_results[1]["observation"] == "b"


def test_bad_tool_call_does_not_block_others():
    calls = []
    final = valid_result("recovered")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_calls=[
                    {"id": "call_1", "name": "nope", "arguments": {}},
                    {"id": "call_2", "name": "echo", "arguments": {"value": "ok"}},
                ],
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls))

    assert agent.run("mixed") == final
    assert calls == ["ok"]
    step = provider.histories[1][0]
    assert step.tool_results[0]["error"] == "unknown tool: nope"
    assert step.tool_results[1]["observation"] == "ok"


def test_max_tool_calls_per_turn():
    calls = []
    final = valid_result("capped")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_calls=[
                    {"id": "call_1", "name": "echo", "arguments": {"value": "a"}},
                    {"id": "call_2", "name": "echo", "arguments": {"value": "b"}},
                    {"id": "call_3", "name": "echo", "arguments": {"value": "c"}},
                ],
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    agent = Agent(provider, echo_registry(calls), max_tool_calls_per_turn=2)

    assert agent.run("many") == final
    assert calls == ["a", "b"]
    step = provider.histories[1][0]
    assert step.tool_results[2]["error"] == "too many tool calls (max 2)"


def test_multiple_tool_calls_run_concurrently():
    final = valid_result("concurrent")
    provider = FakeProvider(
        [
            Decision(
                kind="tool",
                tool_calls=[
                    {"id": "call_1", "name": "slow_a", "arguments": {}},
                    {"id": "call_2", "name": "slow_b", "arguments": {}},
                ],
            ),
            Decision(kind="final", final_answer=final),
        ]
    )
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="slow_a",
            description="slow a",
            parameters={"type": "object", "properties": {}},
            fn=lambda: (time.sleep(0.2), "A")[1],
        )
    )
    registry.register(
        Tool(
            name="slow_b",
            description="slow b",
            parameters={"type": "object", "properties": {}},
            fn=lambda: (time.sleep(0.2), "B")[1],
        )
    )
    agent = Agent(provider, registry)

    start = time.monotonic()
    assert agent.run("go") == final
    elapsed = time.monotonic() - start

    assert elapsed < 0.35
    step = provider.histories[1][0]
    assert [r["tool_call_id"] for r in step.tool_results] == ["call_1", "call_2"]
    assert [r["observation"] for r in step.tool_results] == ["A", "B"]
