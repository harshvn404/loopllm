import os

from fastapi.testclient import TestClient

import agentos.api as api


class FakeAgent:
    def __init__(self, result: str, execution_id: str | None = "exec-1"):
        self._result = result
        self.execution_id = execution_id

    def run(self, objective: str) -> str:
        self.objective = objective
        return self._result


def test_health():
    client = TestClient(api.app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_run_returns_result(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    fake = FakeAgent('{"schema_version":"1.0","status":"completed","answer":"ok","evidence":[],"assumptions":[],"limitations":[],"next_steps":[],"payload":null}')
    monkeypatch.setattr(api, "_build_agent", lambda max_steps, timeout: fake)

    client = TestClient(api.app)
    res = client.post("/run", json={"objective": "hello"})

    assert res.status_code == 200
    body = res.json()
    assert body["execution_id"] == "exec-1"
    assert body["result"]["answer"] == "ok"
    assert fake.objective == "hello"


def test_get_execution_404(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://x")

    class Store:
        def get_execution(self, execution_id):
            return None

    monkeypatch.setattr(api, "ExecutionStore", lambda: Store())
    client = TestClient(api.app)
    res = client.get("/executions/missing")
    assert res.status_code == 404
