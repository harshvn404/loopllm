from __future__ import annotations

import json
from typing import Any

from psycopg.types.json import Jsonb

from .connection import connect


def _json(value: Any) -> Jsonb:
    return Jsonb(value)


class ExecutionStore:
    def __init__(self, database_url: str | None = None):
        self.database_url = database_url

    def _connect(self):
        return connect(self.database_url)

    def create_execution(
        self,
        *,
        objective: str,
        provider: str,
        model: str,
        max_steps: int,
        timeout_seconds: float,
    ) -> str:
        with self._connect() as conn:
            row = conn.execute(
                """
                insert into executions (objective, status, provider, model, max_steps, timeout_seconds)
                values (%s, 'running', %s, %s, %s, %s)
                returning id
                """,
                (objective, provider, model, max_steps, timeout_seconds),
            ).fetchone()
            conn.commit()
        return str(row[0])

    def finish_execution(
        self,
        execution_id: str,
        *,
        status: str,
        final_result: dict | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                update executions
                set status = %s,
                    final_result = %s,
                    error = %s,
                    finished_at = now()
                where id = %s
                """,
                (status, _json(final_result) if final_result is not None else None, error, execution_id),
            )
            conn.commit()

    def insert_step(
        self,
        *,
        execution_id: str,
        seq: int,
        step_index: int,
        kind: str,
        tool_name: str | None = None,
        decision: dict | None = None,
        observation: str | None = None,
        error: str | None = None,
        feedback: str | None = None,
    ) -> str:
        with self._connect() as conn:
            row = conn.execute(
                """
                insert into agent_steps (execution_id, seq, step_index, kind, tool_name, decision, observation, error, feedback)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                returning id
                """,
                (
                    execution_id,
                    seq,
                    step_index,
                    kind,
                    tool_name,
                    _json(decision or {}),
                    observation,
                    error,
                    feedback,
                ),
            ).fetchone()
            conn.commit()
        return str(row[0])

    def insert_tool_execution(
        self,
        *,
        execution_id: str,
        step_id: str,
        tool_name: str,
        tool_call_id: str | None,
        arguments: dict | None,
        status: str,
        result: str | None = None,
        error: str | None = None,
        started_at,
        finished_at,
        duration_ms: int,
    ) -> str:
        with self._connect() as conn:
            row = conn.execute(
                """
                insert into tool_executions (
                    execution_id, step_id, tool_name, tool_call_id, arguments,
                    status, result, error, started_at, finished_at, duration_ms
                )
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                returning id
                """,
                (
                    execution_id,
                    step_id,
                    tool_name,
                    tool_call_id,
                    _json(arguments or {}),
                    status,
                    result,
                    error,
                    started_at,
                    finished_at,
                    duration_ms,
                ),
            ).fetchone()
            conn.commit()
        return str(row[0])
