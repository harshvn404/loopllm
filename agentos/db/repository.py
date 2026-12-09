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


    def get_execution(self, execution_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                select id, objective, status, provider, model, final_result, error, started_at, finished_at
                from executions where id = %s
                """,
                (execution_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "id": str(row[0]),
            "objective": row[1],
            "status": row[2],
            "provider": row[3],
            "model": row[4],
            "final_result": row[5],
            "error": row[6],
            "started_at": row[7].isoformat() if row[7] else None,
            "finished_at": row[8].isoformat() if row[8] else None,
        }

    def list_steps(self, execution_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                select seq, step_index, kind, tool_name, decision, observation, error, feedback, created_at
                from agent_steps where execution_id = %s order by seq
                """,
                (execution_id,),
            ).fetchall()
        return [
            {
                "seq": row[0],
                "step_index": row[1],
                "kind": row[2],
                "tool_name": row[3],
                "decision": row[4],
                "observation": row[5],
                "error": row[6],
                "feedback": row[7],
                "created_at": row[8].isoformat() if row[8] else None,
            }
            for row in rows
        ]

    def list_tool_executions(self, execution_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                select tool_name, tool_call_id, arguments, status, result, error, duration_ms, started_at, finished_at
                from tool_executions where execution_id = %s order by started_at
                """,
                (execution_id,),
            ).fetchall()
        return [
            {
                "tool_name": row[0],
                "tool_call_id": row[1],
                "arguments": row[2],
                "status": row[3],
                "result": row[4],
                "error": row[5],
                "duration_ms": row[6],
                "started_at": row[7].isoformat() if row[7] else None,
                "finished_at": row[8].isoformat() if row[8] else None,
            }
            for row in rows
        ]
