"""Native and text output share a context-independent execution path."""
import json
from types import SimpleNamespace as NS
import pytest
import llm
import harness
import context
import sandbox


def call(code='print(42)', name='execute_python', arguments=None):
    return NS(type='function', id='call_123', function=NS(
        name=name, arguments=json.dumps({'code': code}) if arguments is None else arguments))


def message(calls=None, text=None):
    return NS(content=text, tool_calls=calls)


@pytest.fixture(autouse=True)
def native_enabled(monkeypatch):
    monkeypatch.setattr(llm, 'NATIVE_TOOL_CALLS', True)


def test_native_request_is_optional_and_auto(monkeypatch):
    requests = []
    client = NS(chat=NS(completions=NS(create=lambda **kw: requests.append(kw))))
    llm._create_completion(client, [])
    assert requests[-1]['tools'][0]['function']['name'] == 'execute_python'
    assert requests[-1]['tool_choice'] == 'auto'
    assert requests[-1]['parallel_tool_calls'] is False
    monkeypatch.setattr(llm, 'NATIVE_TOOL_CALLS', False)
    llm._create_completion(client, [])
    assert 'tools' not in requests[-1]
    assert 'tool_choice' not in requests[-1]


@pytest.mark.parametrize('text', [None, 'I will check now.'])
def test_native_call_normalizes_to_fence(text):
    assert llm._response_text(message([call()], text)) == '```python\nprint(42)\n```'


@pytest.mark.parametrize('msg', [
    message([call(), call()]), message([call(name='unknown')]),
    message([call(arguments='{')]), message([call(arguments='[]')]),
    message([call(arguments='{"code":42}')]), message([call('')]),
    message([call(arguments='{"code":"pass","extra":true}')]),
    message([call()], '```python\nprint(99)\n```'),
    message([call('```python\npass\n```')]),
])
def test_bad_native_calls_rejected_before_execution(msg):
    with pytest.raises(llm.InvalidResponseError):
        llm._response_text(msg)


def test_text_format_still_works_with_tools_enabled():
    text = '```python\nprint(42)\n```'
    assert llm._response_text(message(text=text)) == text


def test_native_and_text_round_trip_without_tool_pairing(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    monkeypatch.setattr(llm, 'RESPONSE_LOG_PATH', str(tmp_path / 'responses.jsonl'))
    responses = iter([
        NS(choices=[NS(finish_reason='tool_calls', message=message([call('TIME_LIMIT = 90\nprint(1)')]))]),
        NS(choices=[NS(finish_reason='stop', message=message(text='```python\nprint(2)\n```'))]),
        NS(choices=[NS(finish_reason='stop', message=message(text='Finished.'))]),
    ])
    prompts, executed = [], []
    def create(client, messages):
        prompts.append(messages)
        return next(responses)
    monkeypatch.setattr(llm, '_create_completion', create)
    def run(code, callback, limit, **kw):
        executed.append((code, limit))
        return {'output': 'ok', 'error': None, 'hit_time_limit': False}
    monkeypatch.setattr(sandbox, 'run', run)
    h.run_model_turns()
    assert executed == [('print(1)', 90), ('print(2)', 30)]
    assert prompts[1][1]['content'] == '```python\nTIME_LIMIT = 90\nprint(1)\n```'
    assert all(m['role'] != 'tool' and 'tool_calls' not in m for p in prompts for m in p)
    model_id = h.session.active()[0]['id']
    h.session.evict([model_id], 'Executed print(1).')
    rebuilt = context.build_messages(h.session, {})
    assert not any('TIME_LIMIT' in m['content'] for m in rebuilt if m['role'] == 'assistant')
    assert 'call_123' in (tmp_path / 'responses.jsonl').read_text()


def test_invalid_native_retries_are_bounded(tmp_path, monkeypatch):
    h = harness.Harness(str(tmp_path / 'session.jsonl'))
    attempts = []
    def complete(prompt):
        attempts.append(prompt)
        raise llm.InvalidResponseError('bad native call')
    monkeypatch.setattr(llm, 'complete', complete)
    monkeypatch.setattr(sandbox, 'run', lambda *a, **kw: pytest.fail('executed'))
    with pytest.raises(RuntimeError, match='invalid native tool calls'):
        h.run_model_turns()
    assert len(attempts) == harness.MAX_FORMAT_RETRIES + 1
