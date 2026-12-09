import html
import json
import re
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urlparse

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


class _TextExtractor(HTMLParser):
    IGNORE = {"script", "style", "noscript", "svg", "canvas", "header", "footer", "nav"}
    BLOCK = {
        "p", "div", "section", "article", "main", "li", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6", "pre", "br", "tr", "td", "th",
    }

    def __init__(self) -> None:
        super().__init__()
        self._ignore_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.IGNORE:
            self._ignore_depth += 1
        if tag in self.BLOCK and self._ignore_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.IGNORE and self._ignore_depth > 0:
            self._ignore_depth -= 1
        if tag in self.BLOCK and self._ignore_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0 and data.strip():
            self._parts.append(data)

    def text(self) -> str:
        text = " ".join(self._parts)
        text = html.unescape(text)
        text = text.replace("\xa0", " ")
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        lines = [line for line in lines if line]
        return "\n".join(lines)


def fetch_url(url: str, *, max_bytes: int = 200_000, max_chars: int = 8000, timeout: int = 20) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("url must be http or https")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AgentOS/0.1 (+https://github.com/harshvn404/agentos)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = (response.headers.get("Content-Type") or "").lower()
        raw = response.read(max_bytes + 1)
    truncated = len(raw) > max_bytes
    raw = raw[:max_bytes]
    charset = "utf-8"
    match = re.search(r"charset=([^\s;]+)", content_type)
    if match:
        charset = match.group(1).strip('"\'')
    body = raw.decode(charset, errors="replace")

    if "html" in content_type or "<html" in body.lower() or "<body" in body.lower():
        extractor = _TextExtractor()
        extractor.feed(body)
        text = extractor.text()
    else:
        text = re.sub(r"\s+", " ", body).strip()

    if len(text) > max_chars:
        text = text[:max_chars] + "..."
        truncated = True

    return json.dumps(
        {"url": url, "content_type": content_type, "truncated": truncated, "text": text},
        ensure_ascii=False,
    )


def add_tools(registry: ToolRegistry, api_key: str) -> ToolRegistry:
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
            fn=DeepSeekSearch(api_key).search,
        )
    )
    registry.register(
        Tool(
            name="fetch_url",
            description=(
                "Fetch a URL and return readable page text. Use this after web_search "
                "to read primary sources before making claims."
            ),
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            fn=fetch_url,
        )
    )
    return registry


def build_tools(api_key: str) -> ToolRegistry:
    return add_tools(ToolRegistry(), api_key=api_key)
