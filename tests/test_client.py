"""Unit tests for the Claude client using an injected fake (no SDK, network, or key)."""

import types

import pytest

from dr_forge.llm.client import ClaudeClient

pytestmark = pytest.mark.unit


class _FakeMessages:
    def __init__(self, replies, fail_times=0):
        self._replies = replies
        self._fail_times = fail_times
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("transient 529 overloaded")
        text = self._replies.pop(0) if self._replies else "```python\nx=1\n```"
        block = types.SimpleNamespace(type="text", text=text)
        usage = types.SimpleNamespace(model_dump=lambda: {"input_tokens": 10, "output_tokens": 5})
        return types.SimpleNamespace(content=[block], usage=usage)


class _FakeClient:
    def __init__(self, replies, fail_times=0):
        self.messages = _FakeMessages(replies, fail_times)


def test_sample_k_returns_k_replies_with_parsed_blocks():
    replies = [f"```python\na={i}\n```" for i in range(3)]
    client = ClaudeClient(client=_FakeClient(replies), max_concurrent=3)
    out = client.sample_k_sync(system=[{"type": "text", "text": "sys"}], messages=[{"role": "user", "content": "go"}], k=3)
    assert len(out) == 3
    assert all(r.ok for r in out)
    assert all(len(r.python_blocks) == 1 for r in out)
    assert {r.python_blocks[0] for r in out} == {"a=0", "a=1", "a=2"}
    assert out[0].usage["output_tokens"] == 5


def test_retry_then_success():
    client = ClaudeClient(client=_FakeClient(["```python\nok=1\n```"], fail_times=2), max_retries=5)
    out = client.sample_k_sync(system=[], messages=[], k=1)
    assert out[0].ok
    assert out[0].python_blocks == ["ok=1"]


def test_exhausted_retries_returns_error_reply_not_raise():
    client = ClaudeClient(client=_FakeClient([], fail_times=99), max_retries=1)
    out = client.sample_k_sync(system=[], messages=[], k=1)
    assert not out[0].ok
    assert "RuntimeError" in out[0].error
