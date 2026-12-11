"""Provider metadata must survive empty responses without entering the prompt."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import llm


@pytest.mark.parametrize("content", [None, "", "   ", "Finished."])
def test_complete_logs_provider_metadata(tmp_path, monkeypatch, content):
    path = tmp_path / "state" / "responses.jsonl"
    response = SimpleNamespace(
        id="completion-123", model="resolved-model", provider="provider-name",
        _request_id="request-123",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=90,
                              completion_tokens_details={"reasoning_tokens": 90}),
        choices=[SimpleNamespace(
            index=0, finish_reason="length", native_finish_reason="max_tokens",
            message=SimpleNamespace(content=content, role="assistant",
                                    reasoning="reasoning diagnostic", refusal=None,
                                    reasoning_details=[{"type": "reasoning.text", "text": "detail"}],
                                    tool_calls=[{"function": {"name": "python_code"}}]),
        )],
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: response)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client))
    monkeypatch.setattr(llm.tronsecrets, "OPENROUTER_API_KEY", "secret-api-key")
    monkeypatch.setattr(llm, "RESPONSE_LOG_PATH", str(path))
    prompt = [
        {"role": "system", "content": "private instruction"},
        {"role": "user", "content": [
            {"type": "text", "text": "private user message"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,private"}},
        ]},
    ]
    with pytest.raises(llm.IncompleteResponseError, match="finish_reason=length"):
        llm.complete(prompt)
    text = path.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["request_id"] == "request-123"
    assert record["requested_model"] == llm.MODEL
    assert record["elapsed_seconds"] >= 0
    assert record["request_messages"] == [
        {"role": "system", "text_chars": 19, "image_count": 0},
        {"role": "user", "text_chars": 20, "image_count": 1},
    ]
    metadata = record["response"]
    assert metadata["id"] == "completion-123"
    assert metadata["provider"] == "provider-name"
    assert metadata["model"] == "resolved-model"
    assert metadata["usage"]["completion_tokens_details"]["reasoning_tokens"] == 90
    choice = metadata["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["native_finish_reason"] == "max_tokens"
    message = choice["message"]
    assert message["content_is_none"] == (content is None)
    assert message["content_chars"] == len(content or "")
    if content is not None:
        assert message["content_is_blank"] == (not content.strip())
    assert message["reasoning"] == "reasoning diagnostic"
    assert message["reasoning_details"][0]["text"] == "detail"
    assert message["tool_calls"][0]["function"]["name"] == "python_code"
    assert "refusal" in message
    assert "content" not in message
    assert "secret-api-key" not in text
    assert "private" not in text


def test_logging_failure_does_not_discard_response(tmp_path, monkeypatch, capsys):
    # An existing file cannot also be the log's parent directory.
    blocked = tmp_path / "blocked"
    blocked.write_text("file", encoding="utf-8")
    monkeypatch.setattr(llm, "RESPONSE_LOG_PATH", str(blocked / "responses.jsonl"))
    llm._log_response(SimpleNamespace(choices=[]), [], 0.5)
    assert "could not write response diagnostics" in capsys.readouterr().err
