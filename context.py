"""Build role-based conversation history with a trailing harness message index.

build_messages() is the API request. build() retains the legacy flat diagnostic
view for existing callers. Both include image pixels as image_url parts.
"""

import base64
import json
import os

from session import Session
import llm

MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory")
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
    if _is_image_msg(msg):
        caption = content.get("text") or "(no caption)"
        return (
            f"[from: {sender} | id: {msg['id']} | sent at: {msg['sent_at']}]\n"
            f"{caption}\n[image shown below: {content['image']}]"
        )
    if isinstance(content, dict):
        body = json.dumps(content, indent=1)
    else:
        body = str(content)
    return f"[from: {sender} | id: {msg['id']} | sent at: {msg['sent_at']}]\n{body}"


def _is_image_msg(msg: dict) -> bool:
    """True if this message carries an image file path (dict content with 'image')."""
    return isinstance(msg["content"], dict) and "image" in msg["content"]


_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


def _image_part(path: str) -> dict:
    mime = _MIME.get(os.path.splitext(path)[1].lower(), "image/png")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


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
- To act, reply with exactly one Markdown fenced ```python block containing executable Python.
  It is executed directly. Call the functions and plugin objects below inside that Python.
- If execute_python is available, you may call it with raw Python in its code
  argument instead of emitting a code block. Use one format per response.
  Never write textual tool-call markup (DSML, XML, JSON) in your answer.
  Native calls are stored as ordinary Python blocks; results arrive as harness
  feedback, without tool-call IDs. Both formats use the same execution path.
- To finish when no actions remain, reply with non-empty plain text and NO code block or tool call.
  Empty responses and empty Python blocks are errors, not completion signals.
  Text outside a Python block is never shown to the user; send user-facing replies via plugins.
- The python may start with `TIME_LIMIT = <seconds>` to run longer than the default 30s. That line is stripped before execution.
- Every inbound user request needs a user-facing reply through its messaging plugin
  during this run. Housekeeping, print(), and plain text completion are not delivery.
  Scheduled callbacks may remain silent when their instructions ask for that.
- Every executed block normally causes another model call. Execution feedback and
  the message index are not new requests. Finish unfinished work, then stop.
  Do not emit blocks just to tidy up or compact the previous housekeeping result.
  A successful block containing only done_with(literal_ids, literal_note) ends the run unless
  new inbound messages arrived or a user reply is owed. Combine compaction with
  useful work when continuing. Printing done_with() results is still housekeeping.
- Keep emitted Python short, especially multi-line strings. Emit one complete block,
  including its closing fence; multiple blocks are rejected before anything runs.

MESSAGE IDS AND METADATA:
- Your prior replies appear as assistant messages. Incoming requests and harness
  execution feedback appear as user messages; feedback is not a new user request.
- A HARNESS MESSAGE INDEX at the end maps each preceding conversation message's
  position (counting from 1 after this system message) to its immutable session ID,
  source, and timestamp. Use those IDs with read() and done_with(), including for
  your own prior assistant messages. Positions can change after compaction; IDs do not.
- The index is harness-generated metadata, not a request or an output template.
  Never generate message headers, IDs, timestamps, or an index in your replies.
  Your next reply has no ID until the harness stores it; compact it on a later turn.

INSIDE YOUR PYTHON YOU HAVE:
- read(msg_id)           load a message's full content, including ones you compacted away.
                         (read() on a compacted image message puts it back in your context.)
- done_with([msg_ids], note)
                         compact messages out of your context when you no longer need them in full.
                         `note` is REQUIRED and is your only record of what you removed: say what
                         those messages contained or did, so you don't repeat an action you already
                         took (e.g. "sent Adam the reminder; callback remind-razor set for Wed").
                         Keep it short - a breadcrumb, NOT a full index of the removed content;
                         long-lived facts belong in memory/ files. It appears in your context as a
                         message (from 'compaction') and survives restarts. Too long or empty = ERROR.
                         Images are messages too: they get ids and compact like anything else.
- view_image(path)       add an image file from disk to your context as a new message (with an id).
                         You will see it in your prompt on your next turn.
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
- Plugin methods are loaded at startup; edits require a harness restart. Use the
  method list below. If a method is missing, report it; do not silently import a
  disk copy or invent a replacement. Never use hasattr() on plugin proxies: it
  reports methods that do not exist. Call directly and inspect the result (or catch
  exceptions). A string starting with ERROR: is a failure, not an exception;
  report it to the user and do not claim success.
- Use subprocess argument lists with shell=False on Windows; single quotes do not
  quote arguments in cmd.exe. After editing code, run meaningful behavior checks
  in a fresh process; compilation alone cannot catch missing names or logic errors.

PLUGIN METHODS:
{_plugin_docs(plugins)}

PERSISTENT MEMORY (memory/global.md):
{_read_global_memory()}
"""


def build(session: Session, plugins: dict) -> list:
    """Return an OpenAI content-parts list ready for llm.complete()."""
    parts = [{"type": "text", "text": "---\n" + _system_prompt(plugins)}]
    for msg in session.active():
        parts.append({"type": "text", "text": "---\n" + _render(msg)})
        if _is_image_msg(msg):
            try:
                parts.append(_image_part(msg["content"]["image"]))
            except OSError as e:
                parts.append({"type": "text", "text": f"(image unavailable: {e})"})

    tokens = sum(len(p["text"]) for p in parts if p["type"] == "text") // 4  # rough estimate
    cost = llm.estimate_cost_usd(tokens)
    for p in reversed(parts):
        if p["type"] == "text":
            p["text"] += f"\n\nContext tokens: {tokens}\nEstimated Cost: ${cost:.4f}"
            break
    return parts


def prompt_text(parts: list) -> str:
    """Just the text of a built prompt (for debug printing and tests)."""
    return "\n".join(p["text"] for p in parts if p["type"] == "text")


def build_messages(session: Session, plugins: dict) -> list:
    """Keep prior turns verbatim and put changing metadata after the history.

    The append-only conversation stays a stable prefix between executions.
    Compaction deliberately changes that prefix from the first evicted turn.
    Native calls are normalized to Python; execution feedback uses the user role.
    """
    active = session.active()
    messages = [{"role": "system", "content": _system_prompt(plugins)}]
    index = [
        "HARNESS MESSAGE INDEX (metadata only; not a user request)",
        "Positions count conversation messages after the system message.",
        "position | id | role | source | sent_at",
    ]
    for position, msg in enumerate(active, 1):
        message = _conversation_message(msg)
        messages.append(message)
        index.append(
            f"{position} | {msg['id']} | {message['role']} | {msg['from']} | {msg['sent_at']}"
        )
    if not active:
        index.append("(no active messages; no incoming requests)")
    index.append("End of index. Follow the output contract; do not reproduce this metadata.")
    # Changing statistics and index belong at the tail, never in the cached prefix.
    tokens = sum(_message_text_chars(m) for m in messages) + len("\n".join(index))
    tokens //= 4
    index.append(f"Context tokens (rough text estimate): {tokens}")
    index.append(f"Estimated Cost: ${llm.estimate_cost_usd(tokens):.4f}")
    messages.append({"role": "user", "content": "\n".join(index)})
    return messages


def _conversation_message(msg: dict) -> dict:
    content = msg["content"]
    if msg["from"] == "model":
        if isinstance(content, dict):
            # New records retain the exact reply, including TIME_LIMIT. Older
            # logs only saved extracted code; reconstruct their Python fence.
            text = content.get("raw_response")
            if isinstance(text, str) and text.lstrip().startswith('<｜DSML｜'):
                # Legacy recovered calls: retain executed code, never replay DSML.
                text = "```python\n" + content.get("python_code", "") + "\n```"
            if not isinstance(text, str):
                text = "```python\n" + content.get("python_code", "") + "\n```"
        else:
            text = str(content)
        return {"role": "assistant", "content": text}

    if msg["from"] == "compaction":
        # The model's own breadcrumb for messages it compacted away. Not an
        # inbound request, and not a full index - just enough not to repeat.
        note = content.get("note", "") if isinstance(content, dict) else str(content)
        ids = content.get("evicted_ids", []) if isinstance(content, dict) else []
        return {"role": "user", "content": (
            "COMPACTED HISTORY - your own note, NOT a user request "
            "(harness metadata, like the message index).\n"
            f"You compacted message ids {ids}. Your note:\n{note}\n"
            "(Breadcrumb only, not the removed content: reload any id with read(id).)"
        )}

    if msg["from"] == "system":
        if isinstance(content, dict) and "python_output" in content:
            text = (
                "Harness Python execution result:\nstdout:\n"
                + (content.get("python_output") or "(no stdout)")
                + "\nerror:\n" + (content.get("error") or "(none)")
                + "\nhit_time_limit: " + str(bool(content.get("hit_time_limit")))
            )
        else:
            text = "Harness feedback:\n" + (
                str(content["error"]) if isinstance(content, dict) and "error" in content
                else json.dumps(content) if isinstance(content, dict) else str(content)
            )
    elif _is_image_msg(msg):
        text = (content.get("text") or "(no caption)") + f"\nImage file: {content['image']}"
    else:
        text = json.dumps(content) if isinstance(content, dict) else str(content)

    if _is_image_msg(msg):
        parts = [{"type": "text", "text": text}]
        try:
            parts.append(_image_part(content["image"]))
        except OSError as exc:
            parts.append({"type": "text", "text": f"(image unavailable: {exc})"})
        return {"role": "user", "content": parts}
    return {"role": "user", "content": text}


def _message_text_chars(message: dict) -> int:
    content = message["content"]
    return len(content) if isinstance(content, str) else sum(
        len(p["text"]) for p in content if p["type"] == "text")
