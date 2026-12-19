"""Model adapter. OpenRouter (OpenAI-compatible chat completions)."""

import datetime
import json
import os
import re
import sys
import time
import tronsecrets

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = tronsecrets.MODEL
NATIVE_TOOL_CALLS = getattr(tronsecrets, "NATIVE_TOOL_CALLS", True)
PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_python",
        "description": "Execute Python in Tron's subprocess with plugin proxies. Supply raw Python, without Markdown fences. A leading TIME_LIMIT = n is supported.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}


class InvalidResponseError(ValueError):
    """A native call was malformed or ambiguous; nothing may execute."""


class IncompleteResponseError(RuntimeError):
    """Provider stopped generating before the response was complete."""


def _create_completion(client, messages):
    """Create a completion with a cap, tolerating provider parameter names."""
    attempts = []
    kw = _maxtok_kwargs()
    if kw:
        attempts.append(dict(kw))
        other = "max_completion_tokens" if "max_tokens" in kw else "max_tokens"
        attempts.append({other: LLM_MAX_TOKENS})
    if not attempts:
        attempts.append({})
    last = None
    for kw in attempts:
        try:
            tool_options = ({"tools": [PYTHON_TOOL], "tool_choice": "auto",
                             "parallel_tool_calls": False} if NATIVE_TOOL_CALLS else {})
            return client.chat.completions.create(
                model=MODEL, messages=messages, **tool_options, **kw)
        except Exception as e:
            low = str(e).lower()
            if (kw and any(k in low for k in ('max_tokens', 'max_completion_tokens'))
                    and any(k in low for k in ('unsupported', 'unrecognized',
                                              'unknown parameter', 'not supported'))):
                last = e
                print('[llm] cap param %r rejected; trying next option' % (kw,))
                continue
            raise
    raise last


def _maxtok_kwargs():
    """Provider-correct output-cap kwarg (newer models reject max_tokens)."""
    if LLM_MAX_TOKENS <= 0:
        return {}
    param = ('max_completion_tokens'
             if re.match(r'^(o\d|gpt-5)', str(MODEL).split('/')[-1]) else 'max_tokens')
    return {param: LLM_MAX_TOKENS}

if not MODEL:
    MODEL = "~deepseek/deepseek-flash-latest"

# Rough $/Mtoken for the "Estimated cost" tail in the prompt. Overridable.
INPUT_COST_PER_MTOK = 0.10
OUTPUT_COST_PER_MTOK = 0.40

# Hard ceiling on a single completion. The OpenAI SDK default is 600s;
# without this a hung upstream request blocks the single-threaded message
# loop and looks exactly like 'Tron ignored my message'.
# Overridable via env for slower reasoning models.
LLM_TIMEOUT_SECONDS = int(os.environ.get('TRON_LLM_TIMEOUT', '180'))
LLM_MAX_RETRIES = int(os.environ.get('TRON_LLM_MAX_RETRIES', '2'))
LLM_MAX_TOKENS = int(os.environ.get('TRON_LLM_MAX_TOKENS', '0'))  # output cap; too low truncates long code blocks

RESPONSE_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "state", "llm_responses.jsonl")


def _json_default(value):
    if callable(getattr(value, "model_dump", None)):
        return value.model_dump(mode="json")
    return vars(value)


def _log_response(response, messages, elapsed):
    """Persist provider diagnostics outside the model's conversation context.

    Keep extra provider fields, including native finish reasons and reasoning.
    Replace main answer text with its size; never log request contents or keys.
    """
    try:
        metadata = json.loads(json.dumps(response, default=_json_default))
        for choice in metadata.get("choices", []):
            message = choice.get("message") or {}
            content = message.pop("content", None)
            message["content_is_none"] = content is None
            message["content_chars"] = len(content) if content is not None else 0
            if isinstance(content, str):
                message["content_is_blank"] = not content.strip()
        shape = []
        for message in messages:
            content = message.get("content")
            parts = content if isinstance(content, list) else []
            shape.append({
                "role": message.get("role"),
                "text_chars": len(content) if isinstance(content, str) else sum(
                    len(p.get("text", "")) for p in parts if p.get("type") == "text"),
                "image_count": sum(p.get("type") == "image_url" for p in parts),
            })
        record = {
            "t": "llm_response",
            "sent_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "elapsed_seconds": round(elapsed, 3),
            "requested_model": MODEL,
            "request_messages": shape,
            "request_id": getattr(response, "_request_id", None),
            "response": metadata,
        }
        os.makedirs(os.path.dirname(os.path.abspath(RESPONSE_LOG_PATH)), exist_ok=True)
        with open(RESPONSE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
    except (OSError, TypeError, ValueError) as exc:
        # A diagnostic write failure must not discard an otherwise valid answer.
        print(f"[llm] could not write response diagnostics: {exc}", file=sys.stderr)


def _response_text(message):
    """Normalize native calls to text before they enter execution or history."""
    import sandbox
    calls = getattr(message, 'tool_calls', None) or []
    text = message.content or ""
    if not calls:
        return text
    error = (
        "Invalid native tool call. Nothing in that response was executed. "
        "Use either one execute_python call with a non-empty code string, or "
        "one fenced Python block; do not combine executable formats."
    )
    if len(calls) != 1 or not NATIVE_TOOL_CALLS:
        raise InvalidResponseError(error)
    call = calls[0]
    fn = getattr(call, 'function', None)
    if getattr(call, 'type', None) != 'function' or getattr(fn, 'name', None) != 'execute_python':
        raise InvalidResponseError(error)
    try:
        args = json.loads(fn.arguments)
        if not isinstance(args, dict) or set(args) != {'code'}:
            raise ValueError('unexpected arguments')
        code = args['code']
        if not isinstance(code, str) or not code.strip():
            raise ValueError('empty code')
        # Accompanying prose is harmless; two executable outputs are ambiguous.
        if sandbox.extract_python(text) is not None or sandbox.has_tool_call_markup(text):
            raise ValueError('mixed executable formats')
        block = '```python\n' + code.strip() + '\n```'
        if sandbox.extract_python(block) != code.strip():
            raise ValueError('embedded fences')
    except (ValueError, TypeError, AttributeError) as exc:
        raise InvalidResponseError(error) from exc
    return block


def complete(prompt) -> str:
    """Send the full prompt, return text or a native call normalized to Python.

    prompt is normally a chat messages list from context.build_messages(),
    with instructions in the system role. Plain strings and content-parts
    lists remain supported for standalone callers.
    """
    from openai import OpenAI  # imported lazily so tests don't need it

    api_key = tronsecrets.OPENROUTER_API_KEY
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(base_url=BASE_URL, api_key=api_key,
                   timeout=LLM_TIMEOUT_SECONDS,
                   max_retries=LLM_MAX_RETRIES)
    messages = prompt
    if isinstance(prompt, str) or (prompt and "type" in prompt[0]):
        messages = [{"role": "user", "content": prompt}]
    started = time.monotonic()
    resp = _create_completion(client, messages)
    _log_response(resp, messages, time.monotonic() - started)
    _finish = getattr(resp.choices[0], 'finish_reason', None)
    if _finish == 'length':
        raise IncompleteResponseError(
            "Provider finish_reason=length: response was truncated. Nothing in that "
            "response was executed. Retry with shorter Python and smaller strings; "
            "split unfinished work across complete blocks.")
    return _response_text(resp.choices[0].message)
def estimate_cost_usd(prompt_tokens: int, output_tokens: int = 0) -> float:
    return (prompt_tokens / 1e6) * INPUT_COST_PER_MTOK + (output_tokens / 1e6) * OUTPUT_COST_PER_MTOK
