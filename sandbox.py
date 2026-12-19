"""Runs the model's python in a subprocess with a time limit.

IPC: the model's code calls read()/done_with()/plugin.method(), which put a
request on `request_q` and block on `response_q`. The harness process answers
via the `on_request(op, *args)` callback (runs in a supervisor thread here),
and the worker's final {output, hit_time_limit} dict comes back on `result_q`.

Plugins are injected as proxy objects: any attribute access + call on e.g.
`terminal` becomes a ("call", "terminal", "say", args, kwargs) request. The
plugin itself decides how to route (channels, threads, ...).

Time limit: default 30s. If the model's first line is `TIME_LIMIT = <n>`,
we strip it and use n seconds instead.
"""

import ast
import io
import multiprocessing
import os
import queue
import re
import sys
import traceback

DEFAULT_TIME_LIMIT = 30
# Fence delimiters occupy whole lines; inline backticks are ordinary code.
# Reject incomplete/multiple blocks before executing any side effects.
_OPEN_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*([^\n`]*)\r?\n", re.MULTILINE)
_CLOSE_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*\r?$", re.MULTILINE)
_TIME_LIMIT_RE = re.compile(r"^\s*TIME_LIMIT\s*=\s*(\d+)\s*$")


def has_tool_call_markup(raw_response: str) -> bool:
    """Recognize leaked tool protocols so they cannot silently end a turn."""
    return bool(re.search(
        r"<\s*(?:｜DSML｜|tool_call\b|function_call\b)|\"tool_calls\"\s*:",
        raw_response, re.IGNORECASE,
    ))


class CodeFormatError(ValueError):
    """The response must be corrected before any code can run."""


def _unwrap_python_call(raw):
    """Accept one complete DSML Python call, without guessing missing content."""
    match = re.fullmatch(
        r'\s*<｜DSML｜\s*calls>\s*'
        r'<｜DSML｜\s*invoke name="(?:python|python_code)">\s*'
        r'(?:<｜DSML｜\s*parameter name="code"(?: string="true")?>\s*)?'
        r'(?P<block>```(?:python|py)\s*\n[\s\S]*?\n```)[ \t\r\n]*'
        r'(?:</｜DSML｜\s*parameter>\s*)?'
        r'</｜DSML｜\s*invoke>\s*</｜DSML｜\s*calls>\s*', raw)
    if match:
        block = match.group('block')
        # Optional parameter tags must be paired; no extra calls or parameters.
        outside = re.sub(r'(<\/?｜DSML｜)\s+', r'\1', raw.replace(block, '', 1))
        if (outside.count('<｜DSML｜parameter ') ==
                outside.count('</｜DSML｜parameter>') and
                outside.count('<｜DSML｜invoke ') == 1):
            code = extract_python(block)
            if code and code.strip():
                try:
                    ast.parse(code)
                except SyntaxError:
                    pass
                else:
                    return code
    raise CodeFormatError(
        "Output format error: unsupported or ambiguous tool-call wrapper. "
        "Nothing in that response was executed. Reissue the action as exactly "
        "one complete fenced Python block, without tool-call markup.")


def extract_python(raw_response: str):
    """Pull the single fenced python block out of a raw response.

    Returns None if the model emitted no code (end of turn). Accepts
    case-insensitive tags and legacy bare fences. Invalid Python fences raise
    CodeFormatError so the harness can request a bounded correction.
    """
    # Inspect protocol markup outside code only: strings in Python may contain it.
    outside = raw_response
    opening = _OPEN_FENCE_RE.search(raw_response)
    if opening:
        closing = _CLOSE_FENCE_RE.search(raw_response, opening.end())
        if closing:
            outside = raw_response[:opening.start()] + raw_response[closing.end():]
    if has_tool_call_markup(outside) and opening:
        return _unwrap_python_call(raw_response)
    blocks = []
    position = 0
    while True:
        opening = _OPEN_FENCE_RE.search(raw_response, position)
        if opening is None:
            break
        closing = _CLOSE_FENCE_RE.search(raw_response, opening.end())
        tag = opening.group(1).strip().lower()
        if closing is None:
            if tag in ('python', 'py'):
                raise CodeFormatError(
                    "Output format error: unclosed Python fence; your code was likely "
                    "truncated — keep blocks short. Nothing in that response was executed. "
                    "Reissue the action as exactly one complete fenced Python block.")
            break
        blocks.append(raw_response[opening.end():closing.start()].strip())
        position = closing.end()
    if len(blocks) > 1:
        raise CodeFormatError(
            "Output format error: multiple code blocks. Nothing in that response was "
            "executed. Reissue the action as exactly one fenced Python block.")
    return blocks[0] if blocks else None


def extract_time_limit(code: str) -> tuple[str, int]:
    """Strip a leading `TIME_LIMIT = n` line. Returns (code, seconds)."""
    lines = code.splitlines()
    if lines:
        m = _TIME_LIMIT_RE.match(lines[0])
        if m:
            return "\n".join(lines[1:]).lstrip("\n"), int(m.group(1))
    return code, DEFAULT_TIME_LIMIT


# ---------------------------------------------------------------- worker side

class _PluginProxy:
    """Stands in for a harness plugin inside the model's process.

    Any method call is forwarded to the harness over the request queue and
    the harness-side result is returned. Plugins own their own routing
    (e.g. a discord plugin's say() picks the channel).
    """

    def __init__(self, name, request_q, response_q):
        self.__dict__["_name"] = name
        self.__dict__["_request_q"] = request_q
        self.__dict__["_response_q"] = response_q

    def __getattr__(self, method):
        def call(*args, **kwargs):
            self._request_q.put(("call", (self._name, method, args, kwargs)))
            result = self._response_q.get()
            # Auto-report the outcome into the model's stdout so it can see
            # delivery status without re-running checks (and won't retry a
            # call that already succeeded). Long args/results get truncated.
            preview = ""
            for a in args:
                if isinstance(a, str):
                    preview = a if len(a) <= 120 else a[:117] + "..."
                    break
            result_str = str(result)
            if len(result_str) > 120:
                result_str = result_str[:117] + "..."
            print(f"[{self._name}.{method} -> {result_str}] {preview!r}")
            return result
        return call


def _worker(code: str, plugin_names, request_q, response_q, result_q):
    """Top-level so Windows `spawn` can pickle it. Runs the model's code."""

    def _call(req):
        request_q.put(req)
        return response_q.get()

    def read(msg_id):
        return _call(("read", (msg_id,)))

    def done_with(ids, note=None):
        return _call(("done_with", (ids, note)))

    def view_image(path):
        return _call(("view_image", (path,)))

    namespace = {"read": read, "done_with": done_with, "view_image": view_image}
    for name in plugin_names:
        namespace[name] = _PluginProxy(name, request_q, response_q)

    buf = io.StringIO()
    error = None
    import contextlib
    try:
        with contextlib.redirect_stdout(buf):
            os.chdir(os.path.dirname(os.path.abspath(__file__)))
            exec(code, namespace)
    except BaseException:
        error = traceback.format_exc()

    result_q.put({"output": buf.getvalue(), "error": error})


# --------------------------------------------------------------- parent side

def run(code: str, on_request, time_limit: int = DEFAULT_TIME_LIMIT, plugin_names=()) -> dict:
    """Execute `code` in a fresh subprocess. Blocks up to `time_limit` seconds.

    on_request(op, *args) -> result: called in a supervisor thread for every
    read/done_with/plugin call the model's code makes.

    Returns {"output": str, "error": str|None, "hit_time_limit": bool}.
    """
    ctx = multiprocessing.get_context("spawn")
    request_q, response_q, result_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    proc = ctx.Process(
        target=_worker,
        args=(code, list(plugin_names), request_q, response_q, result_q),
        daemon=True,
    )

    def supervise():
        while True:
            req = request_q.get()
            if req is None:  # sentinel: worker is done, stop the thread
                return
            op, args = req
            try:
                response_q.put(on_request(op, *args))
            except Exception:
                response_q.put("ERROR: " + traceback.format_exc())

    import threading
    try:
        proc.start()
        threading.Thread(target=supervise, daemon=True).start()

        # Drain before joining: a large result fills the pipe, preventing the
        # child's queue feeder from finishing and the process from exiting.
        import time
        deadline = time.monotonic() + time_limit
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"output": "", "error": None, "hit_time_limit": True}
                try:
                    result = result_q.get(timeout=min(0.1, remaining))
                    break
                except queue.Empty:
                    if not proc.is_alive():
                        result = result_q.get(timeout=0.1)
                        break
        except queue.Empty:
            result = {"output": "", "error": "worker exited without producing a result", "hit_time_limit": False}
        return {**result, "hit_time_limit": False}
    finally:
        try:
            request_q.put(None)
        except Exception:
            pass
        if proc.is_alive():
            proc.terminate()
        proc.join()
        proc.close()


# ------------------------------------------------------------- windowless spawn

def _prefer_windowless_children():
    """On Windows, spawn model-code subprocesses with pythonw.exe (if present)
    so each turn does not flash a console window.

    The console is purely cosmetic here: the worker captures its own stdout and
    talks to the parent over multiprocessing pipes, never the console. pythonw
    simply means "no console window" while behaving identically otherwise.
    """
    if os.name != "nt":
        return
    try:
        exe = sys.executable or ""
        cand = os.path.join(os.path.dirname(exe), "pythonw.exe") if exe else ""
        if cand and os.path.exists(cand):
            multiprocessing.set_executable(cand)
    except Exception:
        pass


_prefer_windowless_children()
