import json
import time
import urllib.error
import urllib.request

from agentos.tools.registry import Tool, ToolRegistry


class DeepSeekSearch:
    SUMMARY_LIMIT = 1200

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.url = "https://api.deepseek.com/v1/tools/search"

    def _request(self, query: str) -> dict:
        payload = json.dumps(
            {"query": query, "count": 5, "need_content": False}
        ).encode()
        request = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code in (408, 429) or 500 <= exc.code < 600:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
                    continue
                raise
        raise RuntimeError("search request failed")

    def search(self, query: str) -> str:
        data = self._request(query)
        results = []
        for item in data.get("results", []):
            summary = item.get("summary") or item.get("snippet", "")
            if len(summary) > self.SUMMARY_LIMIT:
                summary = summary[: self.SUMMARY_LIMIT] + "..."
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "summary": summary,
                    "date": item.get("date"),
                    "authority": item.get("authority"),
                }
            )
        return json.dumps({"query": query, "results": results}, ensure_ascii=False)


def add_tools(registry: ToolRegistry, api_key: str | None = None) -> ToolRegistry:
    registry.register(
        Tool(
            name="calculator",
            description="Evaluate a math expression",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            fn=lambda expression: eval(expression, {"__builtins__": {}}, {}),
        )
    )
    if api_key:
        search = DeepSeekSearch(api_key).search
    else:
        search = lambda query: f"Mock results for: {query}"
    registry.register(
        Tool(
            name="web_search",
            description=(
                "Search the web for current information. Returns JSON results "
                "with titles, URLs, and model-friendly summaries."
            ),
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            fn=search,
        )
    )
    return registry


def build_tools(api_key: str | None = None) -> ToolRegistry:
    return add_tools(ToolRegistry(), api_key=api_key)
