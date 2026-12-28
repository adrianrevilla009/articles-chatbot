"""Provider adapters against fake transports: no Ollama or API key needed."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from api.llm.anthropic_llm import AnthropicLLM
from api.llm.base import ProviderRefused, ProviderUnavailable, Source
from api.llm.ollama import OllamaLLM
from api.llm.registry import make_llm

SRC = [Source(1, "a", "a#0", "T", "S", "2026-01-01T00:00:00Z", "Acme revenue was 3.9 billion dollars.", 0)]


def ollama_with(handler):
    return OllamaLLM("qwen2.5:7b", "http://ollama", client=httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://ollama"))


def test_ollama_generate_and_stream():
    seen = {}

    def handler(req):
        body = json.loads(req.content)
        seen["body"] = body
        if body["stream"]:
            lines = [{"message": {"content": "Revenue "}}, {"message": {"content": "was 3.9 [1]."}}, {"done": True, "prompt_eval_count": 50, "eval_count": 7}]
            return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines))
        return httpx.Response(200, json={"message": {"content": " Revenue was 3.9 [1]. "},
                                         "prompt_eval_count": 50, "eval_count": 7})

    m = ollama_with(handler)
    gen = asyncio.run(m.generate("q", SRC))
    assert gen.text == "Revenue was 3.9 [1]." and gen.usage == {"prompt_tokens": 50, "completion_tokens": 7}
    assert seen["body"]["model"] == "qwen2.5:7b" and seen["body"]["options"]["temperature"] == 0
    assert seen["body"]["messages"][0]["role"] == "system"

    async def collect():
        return [t async for t in m.stream("q", SRC)]

    *text, end = asyncio.run(collect())
    assert text == ["Revenue ", "was 3.9 [1]."]
    assert end == "" and end.usage == {"prompt_tokens": 50, "completion_tokens": 7} and end.model == "ollama:qwen2.5:7b"


def test_ollama_down_is_unavailable():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderUnavailable):
        asyncio.run(ollama_with(handler).generate("q", SRC))


class FakeMessages:
    def __init__(self, stop_reason="end_turn"):
        self.stop_reason = stop_reason
        self.params = None

    async def create(self, **params):
        self.params = params
        return SimpleNamespace(
            stop_reason=self.stop_reason, model=params["model"],
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Revenue was 3.9 [1].")],
            usage=SimpleNamespace(input_tokens=100, output_tokens=9),
        )


def test_anthropic_request_shape_and_refusal(monkeypatch):
    msgs = FakeMessages()
    m = AnthropicLLM("claude-opus-5-5", client=SimpleNamespace(beta=SimpleNamespace(messages=msgs)))
    gen = asyncio.run(m.generate("q", SRC))
    assert gen.text == "Revenue was 3.9 [1]." and gen.model == "anthropic:claude-opus-5-5"
    p = msgs.params
    assert p["fallbacks"] == "default" and p["betas"] == ["server-side-fallback-2026-07-01"]
    assert p["output_config"] == {"effort": "low"} and "thinking" not in p and "temperature" not in p

    refusing = AnthropicLLM("claude-opus-5-5", client=SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages("refusal"))))
    with pytest.raises(ProviderRefused):
        asyncio.run(refusing.generate("q", SRC))


def test_anthropic_without_key_is_not_configured(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    m = make_llm("anthropic:claude-opus-5-5")
    assert not m.available()
    with pytest.raises(ProviderUnavailable):
        asyncio.run(m.generate("q", SRC))


def test_registry_specs():
    assert make_llm("none") is None
    assert make_llm("mock:fail").fail
    assert make_llm("ollama:qwen2.5:7b").name == "ollama:qwen2.5:7b"
    with pytest.raises(ValueError):
        make_llm("openai:gpt")
