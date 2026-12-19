"""Regressions from the self-edit/housekeeping loop incident."""

import importlib.util
import os
import queue
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import harness
import llm
import sandbox
import session


def result():
    return {"output": "", "error": None, "hit_time_limit": False}


def messaging_harness(tmp_path):
    h = harness.Harness(str(tmp_path / "session.jsonl"))
    plugin = ModuleType("test_messenger")
    exec('def say(text):\n    return "sent"', plugin.__dict__)
    h.plugins["terminal"] = plugin
    h.add_inbound("terminal", "please fix it")
    return h


def test_budget_warning_allows_delivery_before_cutoff(tmp_path, monkeypatch):
    h = messaging_harness(tmp_path)
    monkeypatch.setattr(harness, 'MAX_MODEL_TURNS', 7)
    prompts = []

    def complete(prompt):
        prompts.append(prompt)
        warning = prompt[-1]['content']
        if '5 model responses remain' in warning:
            return '```python\nterminal.say("Built the APK; optional cleanup remains.")\n```'
        if not h.pending_replies:
            return 'Finished.'
        return '```python\nprint("working")\n```'

    monkeypatch.setattr(llm, 'complete', complete)
    h.run_model_turns()
    assert len(prompts) == 4
    assert 'HARNESS RUN BUDGET' not in prompts[1][-1]['content']
    assert '5 model responses remain' in prompts[2][-1]['content']
    assert not h.pending_replies
    assert h.state == 'idle'


def test_budget_warning_preserves_hard_limit(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    monkeypatch.setattr(harness, 'MAX_MODEL_TURNS', 2)
    prompts = []

    def complete(prompt):
        prompts.append(prompt)
        return '```python\nprint("working")\n```'

    monkeypatch.setattr(llm, 'complete', complete)
    monkeypatch.setattr(sandbox, 'run', lambda *a, **kw: result())
    with pytest.raises(RuntimeError, match='Model turn limit'):
        h.run_model_turns()
    assert len(prompts) == 2
    assert '1 model responses remain' in prompts[-1][-1]['content']
    assert h.state == 'idle'


def test_script_entry_point_defines_helpers_before_running(tmp_path, monkeypatch):
    stored = session.Session(str(tmp_path / "session.jsonl"))
    messages = queue.Queue()
    messages.put(("terminal", "hello"))
    monkeypatch.setattr(queue, "Queue", lambda: messages)
    monkeypatch.setattr(session, "Session", lambda path: stored)
    monkeypatch.setattr(os, "listdir", lambda path: [])
    monkeypatch.setattr(llm, "complete", lambda prompt: '```python\nprint(42)\n```')

    def run(*args, **kwargs):
        messages.put((None, None))
        return result()

    monkeypatch.setattr(sandbox, "run", run)
    runpy.run_path(harness.__file__, run_name="__main__")
    feedback = [m['content'] for m in stored.active() if m['from'] == 'system']
    assert feedback == [{"python_output": "", "error": None, "hit_time_limit": False}]


@pytest.mark.parametrize("error,annotated", [
    ('SyntaxError: unterminated string literal', True),
    ('SyntaxError: unexpected EOF while parsing', True),
    ("SyntaxError: '(' was never closed", True),
    ('ValueError: unexpected EOF in input data', False),
    ('SyntaxError: invalid syntax', False),
    (None, False),
])
def test_truncation_hint_is_specific(error, annotated):
    actual = harness._annotate_truncation(error)
    assert ('likely truncated' in (actual or '')) == annotated


def test_inline_backticks_are_not_fence_delimiters():
    code = 'text = "```python"\nprint(text)'
    assert sandbox.extract_python('```python\n' + code + '\n```') == code


@pytest.mark.parametrize("raw", [
    '```python\nterminal.say("first")\n```\n```python\nprint("second")\n```',
    '```python\nterminal.say("cut off")',
])
def test_invalid_fences_retry_before_any_execution(tmp_path, monkeypatch, raw):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    replies = iter([raw, 'Finished.'])
    monkeypatch.setattr(llm, 'complete', lambda prompt: next(replies))
    monkeypatch.setattr(sandbox, 'run', lambda *a, **kw: pytest.fail('partial code executed'))
    h.run_model_turns()
    assert 'Nothing in that response was executed' in h.session.active()[-1]['content']['error']


def test_invalid_fence_retries_are_bounded(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    monkeypatch.setattr(llm, 'complete', lambda prompt: '```python\nprint(1)')
    with pytest.raises(RuntimeError, match='invalid Python fences'):
        h.run_model_turns()
    assert len(h.session.active()) == harness.MAX_FORMAT_RETRIES + 1


@pytest.mark.parametrize('code', ['done_with([], "sent the reply")', 'print(done_with([], "sent the reply"))'])
def test_compaction_only_stops_without_another_model_call(tmp_path, monkeypatch, code):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    count = []

    def complete(prompt):
        count.append(prompt)
        return '```python\n' + code + '\n```'

    monkeypatch.setattr(llm, 'complete', complete)
    h.run_model_turns()
    assert len(count) == 1
    assert h.state == 'idle'


def test_compaction_does_not_drop_new_inbound_messages(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    prompts = []

    def complete(prompt):
        prompts.append(prompt)
        return '```python\ndone_with([], "note")\n```' if len(prompts) == 1 else 'Finished.'

    def run(*args, **kwargs):
        h.message_queue.put(('terminal', 'new request'))
        return result()

    monkeypatch.setattr(llm, 'complete', complete)
    monkeypatch.setattr(sandbox, 'run', run)
    h.run_model_turns()
    assert len(prompts) == 2
    assert any(m['content'] == 'new request' for m in prompts[1])


@pytest.mark.parametrize('code', [
    'done_with(read("0"))', 'done_with([])\nprint("still working")',
    'x = done_with([])', 'done_with([])\nterminal.say("done")',
])
def test_compaction_detection_does_not_hide_useful_work(code):
    assert not harness._only_compaction(code)


def test_ending_without_reply_gets_correction_then_delivery(tmp_path, monkeypatch):
    h = messaging_harness(tmp_path)
    prompts = []
    replies = iter(['Finished.', '```python\nterminal.say("fixed")\n```', 'Finished.'])

    def complete(prompt):
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr(llm, 'complete', complete)
    h.run_model_turns()
    assert len(prompts) == 3
    assert 'User-facing reply still required' in prompts[1][-2]['content']
    assert not h.pending_replies


def test_compaction_cannot_silence_unanswered_user(tmp_path, monkeypatch):
    h = messaging_harness(tmp_path)
    monkeypatch.setattr(llm, 'complete', lambda prompt: '```python\ndone_with([], "note")\n```')
    with pytest.raises(RuntimeError, match='compacted repeatedly without replying'):
        h.run_model_turns()
    assert h.pending_replies == {'terminal'}


def test_failed_delivery_does_not_count_as_reply(tmp_path):
    h = messaging_harness(tmp_path)
    exec('def say(text):\n    return "ERROR: offline"', h.plugins['terminal'].__dict__)
    assert h.handle_sandbox_request('call', 'terminal', 'say', ('hello',), {}) == 'ERROR: offline'
    assert h.pending_replies == {'terminal'}


def test_run_failure_notifies_user_once(tmp_path, monkeypatch):
    h = messaging_harness(tmp_path)
    delivered = []
    h.plugins['terminal'].delivered = delivered
    exec('def say(text):\n    delivered.append(text)\n    return "sent"',
         h.plugins['terminal'].__dict__)
    monkeypatch.setattr(h, 'load_plugins', lambda: None)
    h.message_queue.put(('terminal', 'new request'))

    def complete(prompt):
        h.message_queue.put((None, None))
        raise RuntimeError('provider unavailable')

    monkeypatch.setattr(llm, 'complete', complete)
    h.run()
    assert len(delivered) == 1
    assert 'agent run failed' in delivered[0]


def test_provider_length_response_is_never_executed(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    monkeypatch.setattr(llm, 'RESPONSE_LOG_PATH', str(tmp_path / 'responses.jsonl'))
    monkeypatch.setattr(llm.tronsecrets, 'OPENROUTER_API_KEY', 'test')
    responses = iter([
        SimpleNamespace(choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(
            content='```python\nterminal.say("partial side effect")\n```'))]),
        SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='Finished.'))]),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: next(responses))))
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=lambda **kw: client))
    monkeypatch.setattr(sandbox, 'run', lambda *a, **kw: pytest.fail('truncated response executed'))
    h.run_model_turns()
    assert 'finish_reason=length' in h.session.active()[0]['content']['error']


def test_explicit_token_cap_is_not_silently_removed(monkeypatch):
    monkeypatch.setattr(llm, 'LLM_MAX_TOKENS', 123)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        param = 'max_tokens' if 'max_tokens' in kwargs else 'max_completion_tokens'
        raise ValueError('unsupported parameter: ' + param)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(ValueError, match='unsupported parameter'):
        llm._create_completion(client, [])
    assert len(calls) == 2
    assert all(c.get('max_tokens', c.get('max_completion_tokens')) == 123 for c in calls)


def test_page_reader_uses_preferred_extractor(monkeypatch):
    path = os.path.join(os.path.dirname(harness.__file__), 'plugins', 'brave_search.py')
    spec = importlib.util.spec_from_file_location('test_brave', path)
    brave = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brave)
    body = 'This is the extracted article text. ' * 20
    monkeypatch.setitem(sys.modules, 'trafilatura', SimpleNamespace(extract=lambda *a, **kw: body))
    monkeypatch.setattr(brave.requests, 'get', lambda *a, **kw: SimpleNamespace(
        status_code=200, url='https://example.com', headers={'Content-Type': 'text/html'},
        text='<html>raw</html>', content=b'raw'))
    monkeypatch.setattr(brave, '_extract_bs4', lambda *a: pytest.fail('preferred body was discarded'))
    text = brave.read_url('https://example.com')
    assert body.strip() in text
    assert 'via trafilatura' in text
