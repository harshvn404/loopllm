import json
import os
from copy import deepcopy

import pytest

from agentos.agents.base import Decision, LLMProvider
from agentos.agents.runtime import Agent
from agentos.db.connection import connect
from agentos.db.migrate import migrate
from agentos.db.repository import ExecutionStore
from agentos.schemas.result import RESULT_EXAMPLE
from agentos.tools.registry import Tool, ToolRegistry

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"),
    reason="DATABASE_URL not set",
)


class FakeProvider(LLMProvider):
    def __init__(self, decisions):
        self.decisions = list(decisions)

    def decide(self, objective, history, tools, on_delta=None):
        return self.decisions.pop(0)


def valid_result(answer: str = "done") -> str:
    result = deepcopy(RESULT_EXAMPLE)
    result["answer"] = answer
    return json.dumps(result)


def test_execution_and_steps_are_persisted():
    migrate()
    store = ExecutionStore()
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
            fn=lambda value: value,
        )
    )
    agent = Agent(
        FakeProvider(
            [
                Decision(kind="tool", tool_calls=[{"id": "call_1", "name": "echo", "arguments": {"value": "hi"}}]),
                Decision(kind="final", final_answer=valid_result("persisted")),
            ]
        ),
        registry,
        store=store,
    )

    result = agent.run("persist this")
    execution_id = agent.execution_id
    assert execution_id
    assert json.loads(result)["answer"] == "persisted"

    with connect() as conn:
        execution = conn.execute(
            "select status, objective, final_result from executions where id = %s",
            (execution_id,),
        ).fetchone()
        steps = conn.execute(
            "select kind, tool_name, observation, error from agent_steps where execution_id = %s order by seq",
            (execution_id,),
        ).fetchall()
        tools = conn.execute(
            "select tool_name, status, result, error from tool_executions where execution_id = %s",
            (execution_id,),
        ).fetchall()
        conn.execute("delete from executions where id = %s", (execution_id,))
        conn.commit()

    assert execution[0] == "completed"
    assert execution[1] == "persist this"
    assert execution[2]["answer"] == "persisted"
    assert steps[0][0] == "tool_batch"
    assert steps[0][1] == "echo"
    assert json.loads(steps[0][2])[0]["observation"] == "hi"
    assert steps[0][3] is None
    assert (steps[1][0], steps[1][1], steps[1][2], steps[1][3]) == ("final", None, None, None)
    assert [(t[0], t[1], t[2], t[3]) for t in tools] == [("echo", "completed", "hi", None)]
