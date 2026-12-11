"""Builds the model prompt: system block + active messages + token/cost tail."""

import json
import os

from session import Session
import llm

MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "memory")
GLOBAL_MEMORY = os.path.join(MEMORY_DIR, "global.md")


def _read_global_memory() -> str:
    try:
        with open(GLOBAL_MEMORY, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return "(no memory/global.md)"


def _render(msg: dict) -> str:
    sender = msg["from"]
    content = msg["content"]
    if isinstance(content, dict):
        body = json.dumps(content, indent=1)
    else:
        body = str(content)
    return f"[from: {sender} | id: {msg['id']} | sent at: {msg['sent_at']}]\n{body}"


# Functions that exist for the harness, never for the model.
_INTERNAL = {"harnessStartup", "deliver"}


def plugin_fns(mod) -> dict:
    """Model-callable functions of a plugin module: {name: function}.

    Convention: any public function defined in the plugin module itself,
    minus harness-internal hooks and lambdas (those are internal wiring).
    """
    import inspect
    return {
        fname: f for fname, f in vars(mod).items()
        if inspect.isfunction(f)
        and f.__module__ == getattr(mod, "__name__", "")
        and fname not in _INTERNAL
        and not fname.startswith("_")
        and f.__name__ != "<lambda>"
    }


def _plugin_docs(plugins: dict) -> str:
    """name -> module. Lists public functions the model may call, with signatures."""
    import inspect
    lines = []
    for name, mod in plugins.items():
        fns = list(plugin_fns(mod).values())
        if not fns:
            lines.append(f"- {name}: (no callable methods)")
            continue
        sigs = ", ".join(f"{name}.{f.__name__}{inspect.signature(f)}" for f in sorted(fns, key=lambda f: f.__name__))
        lines.append(f"- {sigs}")
    return "\n".join(lines) if lines else "(none)"


def _system_prompt(plugins: dict) -> str:
    plugins = plugins or {}
    return f"""You are Tron, a personal coding/automation agent. Messages arrive from plugins; you act by emitting python.

OUTPUT CONTRACT:
- Every reply must be exactly one fenced ```python block. It is executed directly, nothing else in your reply is.
- Prose outside the block is private reasoning. It is never shown to anyone.
- Finish a turn by replying with NO python block at all.
- The python may start with `TIME_LIMIT = <seconds>` to run longer than the default 30s. That line is stripped before execution.

INSIDE YOUR PYTHON YOU HAVE:
- read(msg_id)           load a message's full content, including ones you compacted away.
- done_with([msg_ids])   compact messages out of your context when you no longer need them in full.
- full python otherwise (open(), subprocess, imports...). Working directory is the Tron project root.
  memory/ holds persistent files: memory/global.md is always in your prompt; write other notes/logs there.

LOADED PLUGINS are injected as objects. Calling their methods is how you act in
the world (messaging the user, etc.). Reply to requests through the plugin they
arrived on; each plugin's say() knows how to route its own messages (channels, etc.).
Every plugin call is automatically reported back into your output as a line like:
`[terminal.say -> sent] 'message preview...'`
So you always see delivery status without extra checks. If a say is reported
as sent, the user got it — NEVER send the same message again. Empty
python_output just means your code printed nothing, not that it failed.

PLUGIN METHODS:
{_plugin_docs(plugins)}

PERSISTENT MEMORY (memory/global.md):
{_read_global_memory()}
"""


def build(session: Session, plugins: dict) -> str:
    parts = ["---\n" + _system_prompt(plugins)]
    for msg in session.active():
        parts.append("---\n" + _render(msg))
    prompt = "\n".join(parts)

    tokens = len(prompt) // 4  # rough estimate
    cost = llm.estimate_cost_usd(tokens)
    prompt += f"\n\nContext tokens: {tokens}\nEstimated Cost: ${cost:.4f}"
    return prompt
