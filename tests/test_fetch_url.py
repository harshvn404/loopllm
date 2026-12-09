import json

import pytest

from agentos.tools.implementations.basic import _TextExtractor, fetch_url


class FakeResponse:
    def __init__(self, body: bytes, content_type: str = "text/html; charset=utf-8"):
        self._body = body
        self.headers = {"Content-Type": content_type}

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            return self._body
        return self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_fetch_url_rejects_bad_scheme():
    with pytest.raises(ValueError, match="http or https"):
        fetch_url("file:///etc/passwd")


def test_fetch_url_extracts_html_text(monkeypatch):
    html = b"""
    <html><head><style>body{}</style><script>alert(1)</script></head>
    <body><nav>Menu</nav><h1>Title</h1><p>Hello <b>world</b>.</p><footer>bye</footer></body></html>
    """

    def fake_urlopen(request, timeout):
        assert request.full_url == "https://example.com/page"
        assert timeout == 20
        return FakeResponse(html)

    monkeypatch.setattr("agentos.tools.implementations.basic.urllib.request.urlopen", fake_urlopen)

    result = json.loads(fetch_url("https://example.com/page"))

    assert result["url"] == "https://example.com/page"
    assert result["truncated"] is False
    assert "Title" in result["text"]
    assert "Hello world ." in result["text"]
    assert "alert(1)" not in result["text"]
    assert "Menu" not in result["text"]
    assert "bye" not in result["text"]


def test_fetch_url_truncates_long_text(monkeypatch):
    body = b"<html><body><p>" + (b"word " * 500) + b"</p></body></html>"

    monkeypatch.setattr(
        "agentos.tools.implementations.basic.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(body),
    )

    result = json.loads(fetch_url("https://example.com", max_bytes=200, max_chars=50))

    assert result["truncated"] is True
    assert len(result["text"]) <= 53  # 50 chars + "..."
    assert result["text"].endswith("...")


def test_fetch_url_returns_plain_text(monkeypatch):
    monkeypatch.setattr(
        "agentos.tools.implementations.basic.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(b"hello   world\n\nnext", "text/plain; charset=utf-8"),
    )

    result = json.loads(fetch_url("https://example.com/raw.txt"))

    assert result["content_type"].startswith("text/plain")
    assert result["text"] == "hello world next"
