import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Callable

from agentos.agents.base import LLMProvider, Step
from agentos.db.repository import ExecutionStore
from agentos.schemas.result import validate_result
from agentos.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        max_steps: int = 8,
        timeout: float = 60.0,
        max_final_retries: int = 2,
        max_tool_calls_per_turn: int = 5,
        store: ExecutionStore | None = None,
    ):
        self.provider = provider
        self.tools = tools
        self.max_steps = max_steps
        self.timeout = timeout
        self.max_final_retries = max_final_retries
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.store = store
        self.steps: list[Step] = []
        self.execution_id: str | None = None
        self._step_seq = 0

    def _emit(self, on_event: Callable[[dict], None] | None, event: dict) -> None:
        if on_event:
            on_event(event)

    def _record_step(self, step: Step, kind: str) -> str | None:
        self.steps.append(step)
        if not self.store or not self.execution_id:
            return None
        self._step_seq += 1
        tool_names = [c.get("name") for c in (step.decision.get("tool_calls") or []) if c.get("name")]
        tool_name = tool_names[0] if len(tool_names) == 1 else None
        observation = None
        if step.tool_results:
            observation = json.dumps(step.tool_results, ensure_ascii=False)
        return self.store.insert_step(
            execution_id=self.execution_id,
            seq=self._step_seq,
            step_index=step.index,
            kind=kind,
            tool_name=tool_name,
            decision=step.decision,
            observation=observation,
            error=step.error,
            feedback=step.feedback,
        )

    def run(
        self,
        objective: str,
        on_delta: Callable[[str], None] | None = None,
        on_validation_error: Callable[[list[str], bool], None] | None = None,
        on_event: Callable[[dict], None] | None = None,
    ) -> str:
        deadline = time.monotonic() + self.timeout
        final_retries = 0
        if self.store:
            self.execution_id = self.store.create_execution(
                objective=objective,
                provider=self.provider.__class__.__name__.replace("Provider", "").lower(),
                model=getattr(self.provider, "model", "unknown"),
                max_steps=self.max_steps,
                timeout_seconds=self.timeout,
            )
            logger.info("execution started id=%s model=%s", self.execution_id, getattr(self.provider, "model", "unknown"))
        else:
            logger.info("execution started (no persistence) model=%s", getattr(self.provider, "model", "unknown"))
        self._emit(on_event, {"type": "started", "execution_id": self.execution_id, "model": getattr(self.provider, "model", "unknown")})
        try:
            result = self._run(objective, deadline, final_retries, on_delta, on_validation_error, on_event)
        except Exception as exc:
            logger.exception("execution failed id=%s error=%s", self.execution_id, exc)
            if self.store and self.execution_id:
                self.store.finish_execution(self.execution_id, status="failed", error=str(exc))
            raise
        if self.store and self.execution_id:
            self.store.finish_execution(
                self.execution_id, status="completed", final_result=json.loads(result)
            )
        logger.info("execution completed id=%s steps=%s", self.execution_id, len(self.steps))
        self._emit(on_event, {"type": "completed", "execution_id": self.execution_id})
        return result

    def _run(
        self,
        objective: str,
        deadline: float,
        final_retries: int,
        on_delta: Callable[[str], None] | None,
        on_validation_error: Callable[[list[str], bool], None] | None,
        on_event: Callable[[dict], None] | None,
    ) -> str:
        for index in range(self.max_steps):
            if time.monotonic() > deadline:
                raise TimeoutError("agent exceeded time limit")
            logger.info("step %s: deciding", index)
            self._emit(on_event, {"type": "status", "step": index, "message": "thinking"})
            try:
                decision = self.provider.decide(
                    objective, self.steps, self.tools, on_delta=on_delta
                )
            except Exception as exc:
                logger.warning("step %s: model error: %s", index, exc)
                self._emit(on_event, {"type": "status", "step": index, "message": f"model error: {exc}"})
                self._record_step(Step(index, {}, error=f"model error: {exc}"), "model_error")
                continue
            if decision.kind == "final":
                raw = decision.final_answer or ""
                errors = validate_result(raw)
                if errors:
                    shown = errors[:8]
                    suffix = f" (+{len(errors) - len(shown)} more)" if len(errors) > len(shown) else ""
                    message = "invalid final output: " + "; ".join(shown) + suffix
                    logger.warning("step %s: invalid final output (%s errors)%s", index, len(errors), suffix)
                    self._record_step(Step(index, asdict(decision), error=message), "final_invalid")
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
                    self._record_step(Step(index, {}, feedback=feedback), "validation_feedback")
                    continue
                logger.info("step %s: final answer accepted", index)
                self._record_step(Step(index, asdict(decision)), "final")
                return raw
            calls = list(decision.tool_calls)
            results_by_index: list[dict | None] = [None] * len(calls)
            rows_by_index: list[tuple | None] = [None] * len(calls)
            runnable: list[tuple[int, dict]] = []

            for i, call in enumerate(calls):
                if i >= self.max_tool_calls_per_turn:
                    err = f"too many tool calls (max {self.max_tool_calls_per_turn})"
                    results_by_index[i] = {
                        "tool_call_id": call.get("id"),
                        "name": call.get("name"),
                        "arguments": call.get("arguments", {}),
                        "error": err,
                    }
                    self._emit(on_event, {"type": "tool_error", "step": index, "name": call.get("name"), "error": err})
                else:
                    runnable.append((i, call))

            def run_one(call: dict) -> tuple[dict, tuple]:
                tool_name = call.get("name") or ""
                arguments = call.get("arguments") or {}
                logger.info(
                    "step %s: tool call name=%s args=%s",
                    index,
                    tool_name,
                    json.dumps(arguments, ensure_ascii=False),
                )
                self._emit(on_event, {"type": "tool_call", "step": index, "name": tool_name, "arguments": arguments})
                started = datetime.now(timezone.utc)
                t0 = time.monotonic()
                if call.get("error"):
                    error = str(call["error"])
                    duration_ms = int((time.monotonic() - t0) * 1000)
                    logger.warning("step %s: tool error name=%s error=%s", index, tool_name, error)
                    result = {
                        "tool_call_id": call.get("id"),
                        "name": tool_name,
                        "arguments": arguments,
                        "error": error,
                    }
                    self._emit(on_event, {"type": "tool_result", "step": index, "name": tool_name, "ok": False, "error": error, "duration_ms": duration_ms})
                    return result, (result, "failed", started, datetime.now(timezone.utc), duration_ms)
                try:
                    observation = self.tools.execute(tool_name, arguments)
                    duration_ms = int((time.monotonic() - t0) * 1000)
                    logger.info(
                        "step %s: tool result name=%s duration_ms=%s chars=%s",
                        index,
                        tool_name,
                        duration_ms,
                        len(observation),
                    )
                    result = {
                        "tool_call_id": call.get("id"),
                        "name": tool_name,
                        "arguments": arguments,
                        "observation": observation,
                    }
                    self._emit(on_event, {"type": "tool_result", "step": index, "name": tool_name, "ok": True, "duration_ms": duration_ms, "preview": observation[:300]})
                    return result, (result, "completed", started, datetime.now(timezone.utc), duration_ms)
                except Exception as exc:
                    duration_ms = int((time.monotonic() - t0) * 1000)
                    logger.warning(
                        "step %s: tool error name=%s duration_ms=%s error=%s",
                        index, tool_name, duration_ms, exc,
                    )
                    result = {
                        "tool_call_id": call.get("id"),
                        "name": tool_name,
                        "arguments": arguments,
                        "error": str(exc),
                    }
                    self._emit(on_event, {"type": "tool_result", "step": index, "name": tool_name, "ok": False, "error": str(exc), "duration_ms": duration_ms})
                    return result, (result, "failed", started, datetime.now(timezone.utc), duration_ms)

            if runnable:
                max_workers = min(len(runnable), self.max_tool_calls_per_turn)
                if len(runnable) > 1:
                    logger.info("step %s: running %s tool calls concurrently (workers=%s)", index, len(runnable), max_workers)
                logger.info("step %s: starting %s tool thread(s) for %s call(s)", index, max_workers, len(runnable))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {}
                    for i, call in runnable:
                        logger.info("step %s: scheduling tool thread name=%s id=%s", index, call.get("name") or "", call.get("id"))
                        futures[executor.submit(run_one, call)] = i
                    for future in as_completed(futures):
                        i = futures[future]
                        result, row = future.result()
                        results_by_index[i] = result
                        rows_by_index[i] = row
                        logger.info("step %s: tool thread completed name=%s id=%s", index, result.get("name"), result.get("tool_call_id"))

            tool_results = [r for r in results_by_index if r is not None]
            execution_rows = [r for r in rows_by_index if r is not None]

            step_id = self._record_step(Step(index, asdict(decision), tool_results=tool_results), "tool_batch")
            if self.store and self.execution_id and step_id:
                for result, status, started, finished, duration_ms in execution_rows:
                    self.store.insert_tool_execution(
                        execution_id=self.execution_id,
                        step_id=step_id,
                        tool_name=result.get("name") or "",
                        tool_call_id=result.get("tool_call_id"),
                        arguments=result.get("arguments"),
                        status=status,
                        result=result.get("observation"),
                        error=result.get("error"),
                        started_at=started,
                        finished_at=finished,
                        duration_ms=duration_ms,
                    )
        raise RuntimeError("agent exceeded step limit")
