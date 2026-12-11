"""Regression coverage for tool markup being mistaken for a completed turn."""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import context
import harness
import llm
from session import Session


DSML = (
    '<｜DSML｜calls>\n<｜DSML｜invoke name="python_code">\n'
    '<｜DSML｜parameter name="code" string="true">print(42)'
    '</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜calls>'
)


def test_api_receives_system_role_and_images(monkeypatch):
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="done"))])

    client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda **kw: client))
    monkeypatch.setattr(llm.tronsecrets, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(context, "_image_part", lambda path: {
        "type": "image_url", "image_url": {"url": "data:image/png;base64,test"}})
    session = Session()
    session.add("plugins/telegram", {"text": "look here", "image": "test.png"})
    assert llm.complete(context.build_messages(session, {})) == "done"
    system, user = captured["messages"]
    assert system["role"] == "system"
    assert "OUTPUT CONTRACT" in system["content"]
    assert "No native tools are registered" in system["content"]
    assert user["role"] == "user"
    assert "look here" in context.prompt_text(user["content"])
    assert any(part["type"] == "image_url" for part in user["content"])


def test_dsml_retries_without_executing_markup(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    h.session.add("plugins/telegram", "please check")
    outputs = iter([DSML, '```python\nprint(42)\n```', "Finished."])
    prompts, executed = [], []

    def complete(prompt):
        prompts.append(prompt)
        return next(outputs)

    def run(code, *args, **kwargs):
        executed.append(code)
        return {"output": "42", "error": None, "hit_time_limit": False}

    monkeypatch.setattr(harness.llm, "complete", complete)
    monkeypatch.setattr(harness.sandbox, "run", run)
    h.run_model_turns()
    assert executed == ["print(42)"]
    assert len(prompts) == 3
    correction = context.prompt_text(prompts[1][1]["content"])
    assert "Nothing in that response was executed" in correction
    assert h.state == "idle"
    assert '"t": "model_raw"' in (tmp_path / "session.jsonl").read_text()


def test_repeated_markup_fails_visibly_with_bounded_retries(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return DSML

    monkeypatch.setattr(harness.llm, "complete", complete)
    monkeypatch.setattr(harness.sandbox, "run", lambda *a, **kw: pytest.fail("Markup executed"))
    with pytest.raises(RuntimeError, match="unsupported tool-call markup"):
        h.run_model_turns()
    assert len(calls) == harness.MAX_FORMAT_RETRIES + 1
    assert "Format retry limit reached" in h.session.active()[-1]["content"]["error"]
    assert h.state == "idle"


def test_plain_text_still_ends_turn(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return "No pending actions."

    monkeypatch.setattr(harness.llm, "complete", complete)
    h.run_model_turns()
    assert len(calls) == 1
    assert h.state == "idle"
