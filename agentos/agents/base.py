from __future__ import annotations

import json
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from agentos.schemas.result import PAYLOAD_EXAMPLE, RESULT_EXAMPLE

if TYPE_CHECKING:
    from agentos.tools.registry import ToolRegistry


DeltaCallback = Callable[[str], None]

SYSTEM_PROMPT = (
    "You are a general AI agent. Use tools when needed. "
    "For web research: use web_search to find sources, then use fetch_url on the most relevant "
    "primary URLs before making claims; do not rely on search snippets alone. "
    "When you finish, respond ONLY with a JSON object in json format matching this shape: "
    + json.dumps(RESULT_EXAMPLE)
    + ". For competitor research, set payload.type to competitor_research and make payload.data "
    "exactly this shape: "
    + json.dumps(PAYLOAD_EXAMPLE["data"])
    + ". Use at least five alternatives; each alternative must have only name, pricing, evidence "
    "(an array of URL strings). Use past tense only for events a source confirms already happened; "
    "call unconfirmed future events scheduled or reported, and put contested claims in limitations. "
    "Use exact names, titles, dates, and numbers from tool evidence; do not infer additional titles "
    "or facts. Prefer primary sources. Do not output markdown outside the JSON."
)


@dataclass
class Decision:
    kind: str
    tool_calls: list[dict] = field(default_factory=list)
    final_answer: str | None = None


@dataclass
class Step:
    index: int
    decision: dict
    tool_results: list[dict] = field(default_factory=list)
    error: str | None = None
    feedback: str | None = None


class LLMProvider(ABC):
    @abstractmethod
    def decide(
        self,
        objective: str,
        history: list[Step],
        tools: ToolRegistry,
        on_delta: DeltaCallback | None = None,
    ) -> Decision:
        pass


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        extra_body: dict | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.extra_body = extra_body or {}

    def _stream_message(self, request: urllib.request.Request, on_delta: DeltaCallback) -> dict:
        content: list[str] = []
        calls: dict[int, dict] = {}
        with urllib.request.urlopen(request, timeout=30) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {})
                if delta.get("content"):
                    text = delta["content"]
                    content.append(text)
                    on_delta(text)
                for call_delta in delta.get("tool_calls") or []:
                    index = call_delta.get("index", 0)
                    call = calls.setdefault(
                        index,
                        {
                            "id": None,
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if call_delta.get("id"):
                        call["id"] = call_delta["id"]
                    fn = call_delta.get("function") or {}
                    if fn.get("name"):
                        call["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        call["function"]["arguments"] += fn["arguments"]
        message: dict = {"content": "".join(content)}
        if calls:
            message["tool_calls"] = [calls[key] for key in sorted(calls)]
        return message

    def _parse_tool_calls(self, message: dict) -> list[dict]:
        calls = []
        for i, raw in enumerate(message.get("tool_calls") or []):
            fn = raw.get("function") or {}
            arguments_raw = fn.get("arguments") or "{}"
            error = None
            try:
                arguments = json.loads(arguments_raw)
            except Exception as exc:
                arguments = {}
                error = f"invalid tool arguments: {exc}"
            calls.append(
                {
                    "id": raw.get("id") or f"call_{i}",
                    "name": fn.get("name") or "",
                    "arguments": arguments,
                    "arguments_raw": arguments_raw,
                    "error": error,
                }
            )
        return calls

    def decide(
        self,
        objective: str,
        history: list[Step],
        tools: ToolRegistry,
        on_delta: DeltaCallback | None = None,
    ) -> Decision:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": objective},
        ]
        for step in history:
            if step.feedback:
                messages.append({"role": "user", "content": step.feedback})
            if step.decision.get("kind") == "tool":
                tool_calls = step.decision.get("tool_calls") or []
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call.get("id") or f"call_{step.index}_{i}",
                                "type": "function",
                                "function": {
                                    "name": call.get("name") or "",
                                    "arguments": json.dumps(call.get("arguments", {})),
                                },
                            }
                            for i, call in enumerate(tool_calls)
                        ],
                    }
                )
                for result in step.tool_results:
                    content = result.get("observation")
                    if content is None:
                        content = f"error: {result.get('error', 'unknown error')}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": result.get("tool_call_id") or "",
                            "content": content,
                        }
                    )
            elif step.decision.get("kind") == "final":
                messages.append(
                    {"role": "assistant", "content": step.decision.get("final_answer") or ""}
                )
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools.schemas(),
            "tool_choice": "auto",
        }
        body.update(self.extra_body)
        if on_delta:
            body["stream"] = True
        payload = json.dumps(body).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        if on_delta:
            message = self._stream_message(request, on_delta)
        else:
            with urllib.request.urlopen(request, timeout=30) as response:
                message = json.load(response)["choices"][0]["message"]
        if message.get("tool_calls"):
            return Decision(kind="tool", tool_calls=self._parse_tool_calls(message))
        return Decision(kind="final", final_answer=message["content"])


class DeepSeekProvider(OpenAIProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            extra_body={
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "max_tokens": 4096,
            },
        )
