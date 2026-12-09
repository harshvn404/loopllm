import json
import os
import queue
import threading
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agentos.agents.base import DeepSeekProvider
from agentos.agents.runtime import Agent
from agentos.db.repository import ExecutionStore
from agentos.tools.implementations.basic import build_tools

load_dotenv()

app = FastAPI(title="AgentOS")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    objective: str = Field(min_length=1)
    max_steps: int = Field(default=12, ge=1, le=20)
    timeout: float = Field(default=60.0, gt=0, le=300)


def _build_agent(max_steps: int, timeout: float) -> Agent:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="DEEPSEEK_API_KEY is required")
    store = ExecutionStore() if os.environ.get("DATABASE_URL") else None
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    provider = DeepSeekProvider(api_key=api_key, model=model)
    return Agent(
        provider,
        build_tools(api_key=api_key),
        max_steps=max_steps,
        timeout=timeout,
        store=store,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/run")
def run_agent(request: RunRequest) -> dict[str, Any]:
    agent = _build_agent(max_steps=request.max_steps, timeout=request.timeout)
    try:
        result = agent.run(request.objective)
    except Exception as exc:
        if agent.execution_id:
            raise HTTPException(
                status_code=500,
                detail={"error": str(exc), "execution_id": agent.execution_id},
            )
        raise HTTPException(status_code=500, detail=str(exc))
    return {
        "execution_id": agent.execution_id,
        "result": json.loads(result),
    }


@app.post("/run/stream")
def run_agent_stream(request: RunRequest):
    agent = _build_agent(max_steps=request.max_steps, timeout=request.timeout)
    events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

    def emit(event: dict[str, Any]) -> None:
        events.put((event.get("type", "status"), event))

    def on_delta(chunk: str) -> None:
        events.put(("delta", {"text": chunk}))

    def worker() -> None:
        try:
            result = agent.run(request.objective, on_delta=on_delta, on_event=emit)
            events.put(("result", {"execution_id": agent.execution_id, "result": json.loads(result)}))
        except Exception as exc:
            events.put(("error", {"error": str(exc), "execution_id": agent.execution_id}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        while True:
            item = events.get()
            if item is None:
                break
            name, data = item
            yield _sse(name, data)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/executions/{execution_id}")
def get_execution(execution_id: str) -> dict[str, Any]:
    if not os.environ.get("DATABASE_URL"):
        raise HTTPException(status_code=400, detail="DATABASE_URL is required for execution lookup")
    store = ExecutionStore()
    execution = store.get_execution(execution_id)
    if not execution:
        raise HTTPException(status_code=404, detail="execution not found")
    return execution


@app.get("/executions/{execution_id}/steps")
def get_execution_steps(execution_id: str) -> dict[str, Any]:
    if not os.environ.get("DATABASE_URL"):
        raise HTTPException(status_code=400, detail="DATABASE_URL is required for execution lookup")
    store = ExecutionStore()
    if not store.get_execution(execution_id):
        raise HTTPException(status_code=404, detail="execution not found")
    return {"execution_id": execution_id, "steps": store.list_steps(execution_id)}


@app.get("/executions/{execution_id}/tools")
def get_execution_tools(execution_id: str) -> dict[str, Any]:
    if not os.environ.get("DATABASE_URL"):
        raise HTTPException(status_code=400, detail="DATABASE_URL is required for execution lookup")
    store = ExecutionStore()
    if not store.get_execution(execution_id):
        raise HTTPException(status_code=404, detail="execution not found")
    return {"execution_id": execution_id, "tool_executions": store.list_tool_executions(execution_id)}
