"""
Checks the real SDKs send and read the JSON each provider documents (14 Dec 2026).
The network is replaced, so no API key is needed. This does not prove a live call works.
"""
import json
import sys
from pathlib import Path

import httpx2 as httpx  # the HTTP library inside the openai, anthropic and google-genai packages
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import visibility_core as core


@pytest.fixture
def wire(monkeypatch):
    box = {}

    def send(self, request, **kwargs):
        box["url"], box["body"] = str(request.url), json.loads(request.content)
        return httpx.Response(200, json=box["reply"], request=request)
    monkeypatch.setattr(httpx.Client, "send", send)
    return box


MESSAGE = {"id": "m", "type": "message", "role": "assistant", "status": "completed"}


def test_perplexity(wire):
    wire["reply"] = {
        "id": "r", "object": "response", "created_at": 1, "model": "perplexity/sonar", "status": "completed",
        "output": [{"type": "search_results", "queries": ["q"], "results": [{"id": 1, "title": "t", "url": "https://a.com/x"}]},
                   {**MESSAGE, "content": [{"type": "output_text", "text": "Mamaearth [web:1]", "annotations": []}]}],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost": {"currency": "USD", "total_cost": 0.0031}}}
    r = core._call_once("Perplexity", "k", "perplexity/sonar", "hi", True, "sys")
    assert wire["url"] == "https://api.perplexity.ai/v1/responses"
    assert wire["body"]["tools"] == [{"type": "web_search"}] and wire["body"]["instructions"] == "sys"
    assert (r.text, r.sources, r.searched, r.tokens_in, r.cost_usd) == ("Mamaearth [web:1]", ["https://a.com/x"], True, 10, 0.0031)


def test_openai(wire):
    note = {"type": "url_citation", "start_index": 0, "end_index": 1, "url": "https://b.com", "title": "t"}
    wire["reply"] = {
        "id": "r", "object": "response", "created_at": 1, "model": "gpt-6-luna", "status": "completed",
        "output": [{"id": "w", "type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "q"}},
                   {**MESSAGE, "content": [{"type": "output_text", "text": "Pilgrim", "annotations": [note]}]}],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}
    r = core._call_once("OpenAI", "k", "gpt-6-luna", "hi", True, None)
    assert wire["body"]["tools"] == [{"type": "web_search"}]
    assert (r.text, r.sources, r.searches, r.tokens_out) == ("Pilgrim", ["https://b.com"], 1, 5)


def test_groq(wire):
    wire["reply"] = {"id": "c", "object": "chat.completion", "created": 1, "model": "m", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Pilgrim"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
    r = core._call_once("Groq (free)", "k", "openai/gpt-oss-120b", "hi", True, "sys")
    assert wire["body"]["tools"] == [{"type": "browser_search"}] and wire["body"]["tool_choice"] == "required"
    assert (r.text, r.searched, r.tokens_in) == ("Pilgrim", True, 3)


def test_anthropic(wire):
    cite = {"type": "web_search_result_location", "url": "https://c.com", "title": "t", "encrypted_index": "x", "cited_text": "y"}
    wire["reply"] = {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "stop_reason": "end_turn",
                     "stop_sequence": None, "content": [{"type": "text", "text": "Pilgrim", "citations": [cite]}],
                     "usage": {"input_tokens": 3, "output_tokens": 2, "server_tool_use": {"web_search_requests": 2}}}
    r = core._call_once("Anthropic", "k", "claude-sonnet-5-5", "hi", True, "sys")
    assert (r.text, r.sources, r.searches, r.tokens_in) == ("Pilgrim", ["https://c.com"], 2, 3)


def test_gemini(wire):
    wire["reply"] = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Pilgrim"}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}}
    r = core._call_once("Google Gemini (free)", "k", "gemini-3.5-flash-lite", "hi", True, "sys")
    assert "gemini-3.5-flash-lite" in wire["url"] and "tools" not in wire["body"]
    assert (r.text, r.searched, r.tokens_out) == ("Pilgrim", False, 2)
