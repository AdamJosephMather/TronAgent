"""Regression coverage for invalid responses being mistaken for completion."""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import context
import harness
import llm
import sandbox
from session import Session


DSML = (
    '<｜DSML｜calls>\n<｜DSML｜invoke name="python_code">\n'
    '<｜DSML｜parameter name="code" string="true">print(42)'
    '</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜calls>'
)


def wrapped(code, parameter=True):
    block = '```python\n' + code + '\n```'
    if parameter:
        block = '<｜DSML｜parameter name="code" string="true">' + block + '\n</｜DSML｜parameter>'
    return '<｜DSML｜calls>\n<｜DSML｜invoke name="python">\n' + block + '\n</｜DSML｜invoke>\n</｜DSML｜calls>'


@pytest.mark.parametrize('parameter', [True, False])
@pytest.mark.parametrize('spacing', ['', ' ', '\t'])
def test_recovers_single_complete_python_call(parameter, spacing):
    raw = wrapped('print(42)', parameter).replace('DSML｜', 'DSML｜' + spacing)
    assert sandbox.extract_python(raw) == 'print(42)'


@pytest.mark.parametrize('raw', [
    wrapped('print('), wrapped(''),
    wrapped('print(1)') + wrapped('print(2)'),
    wrapped('print(1)').replace('name="python"', 'name="shell"'),
    wrapped('print(1)').replace('</｜DSML｜calls>', ''),
    wrapped('print(1)').replace('</｜DSML｜parameter>', ''),
    wrapped('print(1)').replace('```python', '```javascript'),
    wrapped('print(1)\n```\n```python\nprint(2)'),
])
def test_rejects_ambiguous_or_incomplete_wrappers(raw):
    with pytest.raises(sandbox.CodeFormatError):
        sandbox.extract_python(raw)


def test_markup_in_python_string_is_preserved():
    code = 'print(\'<｜DSML｜calls>\')'
    assert sandbox.extract_python('```python\n' + code + '\n```') == code


def test_recovered_wrapper_executes_once_and_retains_raw_response(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    raw = wrapped('print(42)')
    responses = iter([raw, 'Finished.'])
    executed = []
    monkeypatch.setattr(llm, 'complete', lambda prompt: next(responses))

    def run(code, *args, **kwargs):
        executed.append(code)
        return {'output': '42', 'error': None, 'hit_time_limit': False}

    monkeypatch.setattr(sandbox, 'run', run)
    h.run_model_turns()
    assert executed == ['print(42)']
    assert h.session.active()[0]['content']['raw_response'] == raw


def test_api_receives_system_role_and_images(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "RESPONSE_LOG_PATH", str(tmp_path / "responses.jsonl"))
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
    system, user, index = captured["messages"]
    assert system["role"] == "system"
    assert "OUTPUT CONTRACT" in system["content"]
    assert "No native tools are registered" in system["content"]
    assert user["role"] == "user"
    assert "look here" in context.prompt_text(user["content"])
    assert any(part["type"] == "image_url" for part in user["content"])
    assert "1 | 0 | user | plugins/telegram" in index["content"]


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
    correction = prompts[1][-2]["content"]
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


@pytest.mark.parametrize("empty", ["", " \n\t", "```python\n\n```"])
def test_empty_response_continues_unfinished_work(tmp_path, monkeypatch, empty):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    h.session.add("plugins/terminal", "write both parts")
    outputs = iter([
        '```python\nprint("part 1 written")\n```', empty,
        '```python\nprint("part 2 written")\n```', "Finished.",
    ])
    prompts, executed = [], []

    def complete(prompt):
        prompts.append(prompt)
        return next(outputs)

    def run(code, *args, **kwargs):
        executed.append(code)
        return {"output": "part written", "error": None, "hit_time_limit": False}

    monkeypatch.setattr(harness.llm, "complete", complete)
    monkeypatch.setattr(harness.sandbox, "run", run)
    h.run_model_turns()
    assert executed == ['print("part 1 written")', 'print("part 2 written")']
    assert len(prompts) == 4
    correction = prompts[2][-2]["content"]
    assert "Continue any unfinished work" in correction
    assert "part 1 written" in prompts[2][2]["content"]
    assert h.state == "idle"
    assert '"t": "model_raw"' in (tmp_path / "session.jsonl").read_text()


def test_repeated_empty_response_fails_with_bounded_retries(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return ""

    monkeypatch.setattr(harness.llm, "complete", complete)
    monkeypatch.setattr(harness.sandbox, "run", lambda *a, **kw: pytest.fail("Empty response executed"))
    with pytest.raises(RuntimeError, match="empty responses"):
        h.run_model_turns()
    assert len(calls) == harness.MAX_FORMAT_RETRIES + 1
    assert "Format retry limit reached" in h.session.active()[-1]["content"]["error"]
    assert h.state == "idle"


def test_successful_code_resets_empty_response_retry_budget(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    outputs = iter(
        [""] * harness.MAX_FORMAT_RETRIES
        + ['```python\nprint(42)\n```']
        + [""] * harness.MAX_FORMAT_RETRIES
        + ["Finished."]
    )
    monkeypatch.setattr(harness.llm, "complete", lambda prompt: next(outputs))
    monkeypatch.setattr(harness.sandbox, "run", lambda *a, **kw: {
        "output": "42", "error": None, "hit_time_limit": False,
    })
    h.run_model_turns()
    assert h.state == "idle"
