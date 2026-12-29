"""The Gemini adapter, against a local HTTP server standing in for the API."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from citefall import llm as llm_mod
from citefall.cli import main
from citefall.errors import LLMRequestFailed
from citefall.llm import LLM, GeminiLLM, _retry_after, cost_usd, default_model, make_llm

QUOTA = "You exceeded your current quota.\n* Quota exceeded for metric: x\nPlease retry in {}."


def reply(text="ok", finish="stop", **usage):
    return 200, {"choices": [{"finish_reason": finish, "message": {"content": text}}],
                 "usage": usage}


def error(code, message):
    return code, [{"error": {"code": code, "message": message}}]


@pytest.fixture
def api(monkeypatch):
    """``api.replies`` are served in order; ``api.requests`` are what came in."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append((self.headers["Authorization"], body))
            code, data = server.replies.pop(0)
            raw = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies, server.waits = [], [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(GeminiLLM, "URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setattr(llm_mod.time, "sleep", server.waits.append)
    yield server
    server.shutdown()
    server.server_close()


def gemini(**kw):
    return GeminiLLM(model="gemini-3.5-flash-lite", api_key="k", **kw)


def test_request_leaves_room_for_thinking_and_usage_bills_it(api):
    api.replies = [reply(" hi ", prompt_tokens=100, completion_tokens=10, total_tokens=150,
                         prompt_tokens_details={"cached_tokens": 40})]
    llm = gemini()
    assert llm.complete("sys", "user", max_tokens=256) == "hi"
    auth, body = api.requests[0]
    assert auth == "Bearer k" and body["model"] == "gemini-3.5-flash-lite"
    assert [m["content"] for m in body["messages"]] == ["sys", "user"]
    assert body["max_tokens"] == 256 + GeminiLLM.THINKING_TOKENS
    # 150 - 100: the 40 thinking tokens are not in completion_tokens
    assert (llm.usage.input_tokens, llm.usage.cache_read_input_tokens,
            llm.usage.output_tokens) == (60, 40, 50)
    assert cost_usd(llm.model, llm.usage) == pytest.approx(
        (60 * 0.3 + 40 * 0.03 + 50 * 2.5) / 1e6)


def test_fenced_json_is_read(api):
    api.replies = [reply('```json\n{"verdict": "GROUNDED"}\n```')]
    assert gemini().complete_json("s", "u") == {"verdict": "GROUNDED"}


def test_quota_error_waits_as_long_as_gemini_says(api):
    api.replies = [error(429, QUOTA.format("37.5s")), reply()]
    assert gemini().complete("s", "u") == "ok"
    assert api.waits == [37.5]


def test_a_quota_that_lasts_hours_fails_at_once(api):
    api.replies = [error(429, QUOTA.format("7h12m3.5s"))]
    with pytest.raises(LLMRequestFailed) as e:
        gemini().complete("s", "u")
    assert str(e.value) == "Gemini API error 429: You exceeded your current quota."
    assert api.waits == []


def test_overload_is_retried_then_reported(api):
    api.replies = [error(503, "high demand")] * 2
    with pytest.raises(LLMRequestFailed, match="503: high demand"):
        gemini(max_attempts=2).complete("s", "u")
    assert len(api.requests) == 2


@pytest.mark.parametrize("response, message", [
    (error(400, "Please pass a valid API key"), "400: Please pass a valid API key"),
    ((404, b"not json"), "404: not json"),
    ((403, b""), "403"),
    (reply("", "content_filter"), "no text .*content_filter"),
    (reply(None, "length"), "no text .*length"),
    ((200, {"choices": []}), "no text"),
])
def test_other_failures_are_not_retried(api, response, message):
    api.replies = [response]
    with pytest.raises(LLMRequestFailed, match=message):
        gemini().complete("s", "u")
    assert len(api.requests) == 1


@pytest.mark.parametrize("text, seconds", [
    ("Please retry in 37.083838381s.", 37.083838381), ("retry in 1h2m3s", 3723),
    ("retry in 250ms", 0.25), ("try again later", None)])
def test_retry_after(text, seconds):
    assert _retry_after(text) == (seconds if seconds is None else pytest.approx(seconds))


def test_the_model_decides_the_adapter_and_the_key(monkeypatch, tmp_path, capsys):
    for var in ("ALEPH_MODEL", "ALEPH_LLM_FIXTURES", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    db = str(tmp_path / "g.db")
    assert main(["--db", db, "ask", "q"]) == 2
    assert "ANTHROPIC_API_KEY not set" in capsys.readouterr().err
    assert main(["--db", db, "--model", "gemini-3.6-flash", "ask", "q"]) == 2
    assert "error: GEMINI_API_KEY not set" in capsys.readouterr().err

    monkeypatch.setenv("GEMINI_API_KEY", "g")
    assert isinstance(make_llm(), GeminiLLM) and default_model().startswith("gemini-")
    assert LLM(api_key="x").model.startswith("claude-")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert isinstance(make_llm(), LLM)
    assert make_llm("gemini-3.6-flash").model == "gemini-3.6-flash"
    monkeypatch.setenv("ALEPH_MODEL", "gemini-3.6-flash")
    assert make_llm().model == "gemini-3.6-flash"


def test_cli_reports_a_refused_request(api, monkeypatch, tmp_path, capsys):
    from citefall.db import Store
    from builders import add_claim

    monkeypatch.delenv("ALEPH_LLM_FIXTURES", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "bad")
    db = tmp_path / "g.db"
    with_claim = Store(db)
    add_claim(with_claim, "90% capacity", subject="battery")
    with_claim.close()
    api.replies = [error(400, "Please pass a valid API key")]
    assert main(["--db", str(db), "--model", "gemini-3.6-flash", "ask", "battery capacity"]) == 2
    assert "error: Gemini API error 400: Please pass a valid API key" in capsys.readouterr().err
