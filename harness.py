"""Tron harness: the main loop.

- Loads plugins from tron/plugins/ (each may define harnessStartup(api) and deliver(text)).
- Consumes plugin messages off a queue, assigns immutable ids, builds the prompt,
  calls the model, runs any python it emits in a sandboxed subprocess, and repeats
  until the model emits no code.

Run:  python tron/harness.py   (needs OPENROUTER_API_KEY set in tronsecrets)
"""

import importlib.util
import json
import os
import queue
import sys
import threading
import traceback
import ast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import context as context_mod  # noqa: E402
import llm  # noqa: E402
import sandbox  # noqa: E402
import tronsecrets  # noqa: E402
from session import Session  # noqa: E402

MAX_MODEL_TURNS = getattr(tronsecrets, "MAX_MODEL_TURNS", 512)
if type(MAX_MODEL_TURNS) is not int or MAX_MODEL_TURNS < 1:
    raise ValueError("tronsecrets.MAX_MODEL_TURNS must be a positive integer")
MAX_FORMAT_RETRIES = 2
PLUGINS_DIR = os.path.join(HERE, "plugins")
STATE_DIR = os.path.join(HERE, "state")
SESSION_FILE = os.path.join(STATE_DIR, "session.jsonl")


_TRUNC_MARKERS = ('unterminated string literal', 'unexpected eof',
                  'was never closed', 'unexpected end of file')


def _annotate_truncation(err):
    """Offer a possibility, not a diagnosis: malformed code can look truncated."""
    if err and 'SyntaxError' in err and any(m in err.lower() for m in _TRUNC_MARKERS):
        return err + (
            "\n\n[harness] Your code was likely truncated — keep blocks short. "
            "Check quotes and brackets, and avoid long multi-line string literals.")
    return err


def _only_compaction(code):
    """Recognize standalone done_with(literal_ids, literal_note) calls without other work."""
    def is_compaction(call):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == 'done_with'):
            return False
        if not all(kw.arg == 'note' for kw in call.keywords):
            return False
        for arg in list(call.args) + [kw.value for kw in call.keywords]:
            ast.literal_eval(arg)
        return True

    try:
        body = ast.parse(code).body
        for stmt in body:
            if not isinstance(stmt, ast.Expr):
                return False
            call = stmt.value
            if is_compaction(call):
                continue
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == 'print' and not call.keywords and call.args
                    and all(is_compaction(arg) for arg in call.args)):
                return False
        return bool(body)
    except (SyntaxError, ValueError, TypeError):
        return False


class PluginAPI:
    """What plugins get at startup."""

    def __init__(self, harness):
        self._harness = harness

    def insert_plugin_msg(self, plugin: str, content):
        """Inbound: plugin -> Tron.

        content may be a str, or a dict like {"text": caption, "image": path}
        for messages that carry an image file from disk.
        """
        self._harness.message_queue.put((plugin, content))

    def shutdown(self):
        self._harness.shutdown_event.set()
        self._harness.message_queue.put((None, None))

    def get_state(self) -> str:
        """Current harness state: 'idle', 'thinking', or 'running'."""
        return self._harness.state

    def on_state_change(self, callback):
        """Register callback(new_state); called on every state transition.

        Plugins use this for e.g. Telegram 'typing...' indicators.
        """
        self._harness.state_observers.append(callback)


class Harness:
    def __init__(self, session_path: str = SESSION_FILE):
        os.makedirs(os.path.dirname(os.path.abspath(session_path)), exist_ok=True)
        self.session = Session(session_path)
        if self.session.get("0") is not None:
            print(f"[harness] resumed session with {len(self.session._messages)} stored message(s)")
        self.message_queue = queue.Queue()
        self.shutdown_event = threading.Event()
        self.plugins = {}  # name -> module
        self.pending_replies = set()  # messaging plugins with new user input
        self.debug = os.environ.get("TRON_DEBUG") == "1"
        # Harness state: idle | thinking | running. Plugins observe via api.on_state_change.
        self.state = "idle"
        self.state_observers = []

    def set_state(self, new_state: str):
        if new_state == self.state:
            return
        self.state = new_state
        for cb in list(self.state_observers):
            try:
                cb(new_state)
            except Exception:
                print(f"[harness] state observer failed:\n{traceback.format_exc()}")

    # ------------------------------------------------------------ plugins

    def _load_disabled_plugins(self):
        """Plugin names to skip, read from state/disabled_plugins.txt.

        Instance-specific and gitignored: lets one deployment disable a plugin
        (e.g. 'terminal') without affecting everyone else's checkout.
        One plugin name per line; blank lines and lines starting with '#' are ignored.
        """
        disabled = set()
        path = os.path.join(HERE, "state", "disabled_plugins.txt")
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        disabled.add(line)
        except FileNotFoundError:
            pass
        except Exception:
            print(f"[harness] could not read {path}:\n{traceback.format_exc()}")
        return disabled

    def load_plugins(self):
        api = PluginAPI(self)
        disabled = self._load_disabled_plugins()
        for fname in sorted(os.listdir(PLUGINS_DIR)):
            if not fname.endswith(".py") or fname.startswith("_") or fname == "base.py":
                continue
            name = fname[:-3]
            if name in disabled:
                print(f"[harness] skipping disabled plugin: {name}")
                continue
            path = os.path.join(PLUGINS_DIR, fname)
            spec = importlib.util.spec_from_file_location(f"tron_plugins.{name}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.plugins[name] = mod
            if hasattr(mod, "harnessStartup"):
                try:
                    mod.harnessStartup(api)
                except Exception:
                    print(f"[harness] plugin {name} failed to start:\n{traceback.format_exc()}")
            print(f"[harness] loaded plugin: {name}")

    # ------------------------------------------------------- sandbox tools

    def handle_sandbox_request(self, op: str, *args):
        """Called by the sandbox supervisor thread for read/done_with/view_image/say."""
        if op == "read":
            msg = self.session.get(args[0])
            if msg is None:
                return f"ERROR: no message id {args[0]}"
            content = msg["content"]
            # Image content can't travel through stdout as pixels, so reading a
            # compacted image message restores it to the active context instead.
            if isinstance(content, dict) and "image" in content:
                if self.session.restore(args[0]):
                    return f"image message {args[0]} restored to your context ({content['image']})"
                return f"image message {args[0]} is already in your context ({content['image']})"
            return json.dumps(content)
        if op == "view_image":
            path = os.path.abspath(os.path.expanduser(args[0]))
            if not os.path.isfile(path):
                return f"ERROR: no such image file: {path}"
            msg_id = self.session.add("images", {"image": path})
            return (
                f"image added to your context as message id {msg_id}: {path} "
                f"(you'll see it next turn; compact with done_with(['{msg_id}']))"
            )
        if op == "done_with":
            ids, note = args[0], args[1] if len(args) > 1 else None
            try:
                evicted, unknown, note_id = self.session.evict(ids, note)
            except ValueError as exc:
                return f"ERROR: nothing was compacted. {exc}"
            if not evicted:
                return f"ERROR: nothing was compacted (unknown ids: {unknown})."
            return (f"compacted {evicted}"
                    + (f" (unknown ids: {unknown})" if unknown else "")
                    + f"; note saved as message {note_id}")
        if op == "call":
            plugin_name, method, args, kwargs = args
            mod = self.plugins.get(plugin_name)
            if mod is None:
                return f"ERROR: no such plugin '{plugin_name}'. Loaded: {list(self.plugins)}"
            from context import plugin_fns
            fn = plugin_fns(mod).get(method)
            if fn is None:
                return f"ERROR: plugin '{plugin_name}' has no method '{method}'"
            try:
                result = fn(*args, **kwargs)
                if method == "say" and result == "sent":
                    self.pending_replies.discard(plugin_name)
                return result
            except Exception:
                return "ERROR: " + traceback.format_exc()
        return f"ERROR: unknown op {op}"

    # ----------------------------------------------------------- main loop

    def add_inbound(self, plugin, content):
        msg_id = self.session.add(f"plugins/{plugin}", content)
        mod = self.plugins.get(plugin)
        if mod is not None and "say" in context_mod.plugin_fns(mod):
            self.pending_replies.add(plugin)
        return msg_id

    def require_replies(self):
        if not self.pending_replies:
            return False
        self.session.add("system", {"error": (
            "User-facing reply still required via "
            + ", ".join(f"{name}.say(...)" for name in sorted(self.pending_replies))
            + ". Housekeeping and plain text are not delivered. Send the user a "
            "reply before ending; do not repeat messages already reported sent."
        )})
        return True

    def drain_queue(self) -> list:
        """Pull every currently-pending plugin message into the session."""
        batch = []
        while True:
            try:
                plugin, content = self.message_queue.get_nowait()
            except queue.Empty:
                return batch
            if plugin is None:  # shutdown sentinel
                self.shutdown_event.set()
                return batch
            msg_id = self.add_inbound(plugin, content)
            batch.append(msg_id)

    def run_model_turns(self):
        format_failures = 0
        reply_failures = 0
        try:
            for turn in range(MAX_MODEL_TURNS):
                # Pick up any messages that arrived while we were thinking or
                # running, so they're seen on the very next model turn.
                self.drain_queue()
                if self.shutdown_event.is_set():
                    return
                prompt = context_mod.build_messages(self.session, self.plugins)
                remaining = MAX_MODEL_TURNS - turn
                if remaining <= 5:
                    prompt.append({"role": "user", "content": (
                        "HARNESS RUN BUDGET (metadata, not a new user request): "
                        f"{remaining} model responses remain, including this one. "
                        "The run will stop at the limit. Finish essential verification "
                        "and send a user-facing reply through the originating messaging "
                        "plugin now, stating completed work, results or artifact paths, "
                        "and anything unfinished. Defer optional housekeeping. "
                        "After delivery, end with non-empty plain text and no code block."
                    )})
                if self.debug:
                    print(f"\n[debug turn {turn}]\n{json.dumps(prompt, ensure_ascii=False)}\n[/debug]\n")
                self.set_state("thinking")
                try:
                    raw = llm.complete(prompt)
                except llm.InvalidResponseError as exc:
                    format_failures += 1
                    self.session.add("system", {"error": str(exc)})
                    if format_failures > MAX_FORMAT_RETRIES:
                        raise RuntimeError("Model repeatedly returned invalid native tool calls") from exc
                    continue
                except llm.IncompleteResponseError as exc:
                    format_failures += 1
                    self.session.add("system", {"error": str(exc)})
                    if format_failures > MAX_FORMAT_RETRIES:
                        raise RuntimeError("Model repeatedly returned truncated responses") from exc
                    continue
                if self.debug:
                    print(f"[debug model]\n{raw}\n[/debug]")

                try:
                    code = sandbox.extract_python(raw)
                except sandbox.CodeFormatError as exc:
                    self.session.log_model_raw(raw)
                    format_failures += 1
                    self.session.add("system", {"error": str(exc)})
                    if format_failures > MAX_FORMAT_RETRIES:
                        raise RuntimeError("Model repeatedly emitted invalid Python fences") from exc
                    continue
                if not raw.strip() or (code is not None and not code.strip()):
                    self.session.log_model_raw(raw)
                    format_failures += 1
                    error = (
                        "Output format error: the response was empty or contained an empty "
                        "Python block. An empty response does not signal completion. "
                        "Nothing in that response was executed. Continue any unfinished work "
                        "with exactly one Markdown fenced ```python block. If no actions "
                        "remain, reply with non-empty plain text and no code block."
                    )
                    if format_failures > MAX_FORMAT_RETRIES:
                        self.session.add("system", {"error": error + " Format retry limit reached."})
                        raise RuntimeError("Model repeatedly emitted empty responses")
                    self.session.add("system", {"error": error})
                    print("[harness] empty model response; requesting continuation")
                    continue

                if code is None and sandbox.has_tool_call_markup(raw):
                    self.session.log_model_raw(raw)
                    format_failures += 1
                    error = (
                        "Output format error: textual tool-call markup is unsupported. "
                        "Nothing in that response was executed. Reissue the intended action "
                        "as exactly one Markdown fenced ```python block or one native "
                        "execute_python call if available. Call plugin methods "
                        "directly inside Python; do not emit DSML, XML, or JSON tool calls."
                    )
                    if format_failures > MAX_FORMAT_RETRIES:
                        self.session.add("system", {"error": error + " Format retry limit reached."})
                        raise RuntimeError("Model repeatedly emitted unsupported tool-call markup")
                    self.session.add("system", {"error": error})
                    print("[harness] unsupported tool-call markup; requesting a Python block")
                    continue

                if code is None:
                    # Model finished the turn (or broke the output contract).
                    # Either way, leave a trace in the event log so a silent
                    # turn-end is never invisible. Logged as t='model_raw',
                    # which is NOT part of the model's context.
                    self.session.log_model_raw(raw)
                    if self.require_replies():
                        reply_failures += 1
                        if reply_failures > MAX_FORMAT_RETRIES:
                            raise RuntimeError("Model ended without delivering a user-facing reply")
                        continue
                    print(f"[harness] turn ended with no python block (raw {len(raw)} chars); logged as model_raw")
                    return  # model finished the turn

                format_failures = 0
                code, time_limit = sandbox.extract_time_limit(code)
                self.session.add("model", {"python_code": code, "raw_response": raw})
                self.set_state("running")
                result = sandbox.run(code, self.handle_sandbox_request, time_limit, plugin_names=list(self.plugins))
                result['error'] = _annotate_truncation(result.get('error'))
                self.session.add(
                    "system",
                    {
                        "python_output": result["output"],
                        "error": result["error"],
                        "hit_time_limit": result["hit_time_limit"],
                    },
                )
                if (_only_compaction(code) and not result['error']
                        and not result['hit_time_limit'] and not self.drain_queue()):
                    if self.require_replies():
                        reply_failures += 1
                        if reply_failures > MAX_FORMAT_RETRIES:
                            raise RuntimeError("Model compacted repeatedly without replying")
                        continue
                    print("[harness] compaction-only block completed; ending turn")
                    return
            raise RuntimeError("Model turn limit reached before completion")
        finally:
            self.set_state("idle")

    def run(self):
        self.load_plugins()
        print("[harness] ready. Type messages to talk to Tron.")
        while not self.shutdown_event.is_set():
            batch = self.message_queue.get()
            if batch[0] is None:  # shutdown sentinel
                break
            try:
                # Preserve FIFO order: putting this message back moves it behind
                # any messages that arrived since get().
                self.add_inbound(batch[0], batch[1])
                self.run_model_turns()
            except Exception:
                self.session.add("system", {"error": traceback.format_exc()})
                print(f"[harness] turn failed:\n{traceback.format_exc()}")
                for name in sorted(self.pending_replies):
                    status = self.handle_sandbox_request(
                        "call", name, "say",
                        ("I couldn't complete this request because the agent run failed. "
                         "The harness recorded the error for diagnosis.",), {})
                    print(f"[harness] failure notification via {name}: {status}")
        print("[harness] shutting down")


if __name__ == "__main__":
    Harness().run()
