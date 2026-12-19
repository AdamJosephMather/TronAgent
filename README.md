# Tron

A small personal automation agent. Send it a message through the terminal or
Telegram; Tron asks a model for Python, runs that Python in a subprocess, and
feeds the results back until the model finishes. Plugins provide messaging,
scheduling, Gmail, and Google Calendar access.

Conversation history and scheduled callbacks survive restarts. The model can
remove messages from its active context without deleting them from the log.

## Quick start

Use Python 3.10 or newer. Run these commands from this repository's directory
(the one containing `harness.py`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install openai requests pytest
```

Create `tronsecrets.py` alongside `harness.py`:

```python
OPENROUTER_API_KEY = "your-openrouter-api-key"
MODEL = "your-model-id"
MAX_MODEL_TURNS = 512  # Optional; defaults to 512 model responses per run.
NATIVE_TOOL_CALLS = True  # Allow execute_python alongside ordinary code blocks.
```

Choose a model available through OpenRouter. For image input, choose one that
supports vision. `llm.py` contains the base URL and model fallback.

Create `plugins/pluginhelpers/pluginsecrets.py`, even if you only use the terminal:

```python
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_ALLOWED_USER_IDS = []  # Add your numeric Telegram user ID to enable access.
GOOGLE_CLIENT_ID = ""
GOOGLE_CLIENT_SECRET = ""
```

Start Tron:

```powershell
.\.venv\Scripts\python.exe harness.py
```

Type a request into the terminal. An empty line or end of input shuts it down.
Run from the repository directory so relative paths used by generated code resolve
consistently. Keep secret files, OAuth tokens, and session logs private; the
repository's `.gitignore` excludes the secret files and runtime state.

## How execution works

1. A plugin puts an incoming message on a queue.
2. The harness gives it an immutable ID and appends it to `state/session.jsonl`.
3. The prompt includes instructions, plugin method signatures, active messages,
   images, and a rough token/cost estimate.
4. The model returns a fenced Python block or a native `execute_python` call.
   Native calls are converted to fenced Python. The harness executes it in a fresh
   subprocess and records its output or exception.
5. The model sees the result on its next turn. Non-empty plain text without a code block
   ends the turn; user-facing replies must go through a plugin such as
   `terminal.say()` or `telegram.say()`.

Empty responses, empty Python blocks, and unsupported tool-call markup trigger
up to two consecutive format retries. If those retries fail, Tron records an
error and stops the turn instead of treating the response as completion.
Native calls use the API's structured `tool_calls` field, never parsed DSML text.
`execute_python` takes one JSON argument, `code`, containing raw Python. One call
is allowed per response; mixing a call with a code block is rejected before any
execution. Both paths store ordinary Python blocks and execution feedback in
conversation history, so compaction cannot leave orphaned tool-call IDs. Original
provider tool fields remain in `state/llm_responses.jsonl` for diagnosis. Textual
DSML/XML wrappers are rejected and retried rather than repaired.

Fences must open and close on their own lines. Inline backticks inside Python
strings are safe. Multiple blocks and unclosed Python fences are rejected before
anything runs. Provider responses marked `finish_reason=length` are also rejected
before execution and retried with instructions to emit shorter code. An explicit
`TRON_LLM_MAX_TOKENS` cap is preserved even when trying another parameter name.

Every executed block normally prompts another model call. A successful block
containing only `done_with()` calls with literal arguments ends the run when no
new messages are queued, preventing repeated housekeeping. Combine compaction
with useful work if the task must continue. The harness tracks new input from
messaging plugins until a `say()` returns `sent`; attempts to finish or only
compact without replying receive a bounded correction. Scheduler callbacks do
not require a reply. Failed runs notify messaging plugins still awaiting replies.

Plugin methods are loaded once at startup. Restart after editing them. The
system prompt explains proxy introspection, `ERROR:` results, delivery status,
Windows subprocess quoting, short code, and behavior checks after self-edits.

Python runs have a 30-second default limit. A leading `TIME_LIMIT = 90` line
changes that run's limit to 90 seconds. Each model response gets a fresh Python
namespace, so use files for data that needs to survive between runs. A request
can take up to 512 model turns by default before the harness stops it. Set the
positive integer `MAX_MODEL_TURNS` in `tronsecrets.py` to change this limit, then
restart Tron. During the last five
turns, the harness warns the model to finish essential checks, deliver results
(including unfinished work), and end the run before the cutoff.

Despite its name, `sandbox.py` provides process isolation and a timeout, **not a
security boundary**. Generated code can access files, launch programs, and use
the network with the permissions of the account running Tron. Plugin calls run
in the harness process; terminating a worker does not undo their effects.

## Plugins

| Plugin | Purpose |
| --- | --- |
| `terminal` | Receive console input and print replies. |
| `telegram` | Receive text/photos, send text/photos, and show typing status. |
| `scheduler` | Queue callbacks at a time or on a recurring schedule. |
| `google` | Connect Google accounts and work with Gmail and Calendar. |

The `tronchat` plugin serves the native Android **Tron** companion in the sibling
`../../TronChat` project. It supports password-authenticated text and images in
both directions, persistent history, typing state, and optional Firebase push.
It generates a password in `state/tronchat/password.txt` on first startup and
listens on port 8766 (`TRONCHAT_HOST` / `TRONCHAT_PORT` override the listener).
Use native TLS or an HTTPS reverse proxy for internet access; DuckDNS alone does
not provide TLS or port forwarding. Native TLS reads private `state/tronchat/tls.json`
(`cert_file` and `key_file`), or `TRONCHAT_TLS_CERT` and `TRONCHAT_TLS_KEY`.
Existing certificate files are reloaded after renewal without interrupting active
connections. Incomplete or invalid configured TLS does not fall back to HTTP.
Incoming messages use the same harness contract as
Telegram; replies use `tronchat.say(text)` or
`tronchat.send_photo(path, caption=None)`. Outgoing messages persist for offline
devices. Firebase is optional: set `TRONCHAT_FIREBASE_CREDENTIALS` to a private
service-account JSON path (or install `state/tronchat/firebase-service-account.json`)
and configure the Android project before rebuilding.
Android app version 1.2 uses Firebase alerts and finite foreground history fetches;
it has no permanent connection, polling loop, or ongoing foreground-service
notification. Push payloads contain a generic notification and message ID; long
text and images stay behind the authenticated HTTPS API. The app fetches history
on open, after sending, on a foreground Firebase callback, or on manual refresh.
See the companion project's README for connection, build, signing, and Firebase
instructions. Server image validation requires Pillow.

The harness discovers `.py` files in `plugins/`, excluding files beginning with
`_` and the documentation-only `base.py`. To disable plugins for one deployment,
create `state/disabled_plugins.txt` with one plugin name per line. Blank lines
and lines beginning with `#` are ignored.

### Telegram

Create a bot with BotFather and set `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_ALLOWED_USER_IDS` in `plugins/pluginhelpers/pluginsecrets.py`:

```python
TELEGRAM_ALLOWED_USER_IDS = [123456789]  # Replace with your numeric user ID.
```

Restart Tron after changing the allowlist, then message the bot privately.
Only listed users in private chats can submit requests. Missing, empty, or
invalid allowlists block everyone. Groups and channels are rejected, even if an
allowed user posts there. Rejected senders cannot change the reply destination
or trigger photo downloads. Their numeric user IDs are printed in local logs;
verify an ID belongs to you before adding it. Explicit outbound chat IDs are
also restricted to the allowlist.

The plugin uses long polling, so it does not need a public webhook.

Replies default to the most recently active chat; `say()` and `send_photo()`
also accept an explicit allowlisted `chat_id`. Allowed users share the same
agent session, so add only people you trust with the agent's access.
Telegram messages longer than
the service's accepted size are not split automatically.

### Google

Configure an OAuth client for the Gmail and Calendar APIs, then set
`GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in the plugin secrets file.
The plugin requests Gmail modify/send and Calendar scopes and uses
`http://localhost:8931/callback` as its OAuth redirect URI. Your OAuth client
configuration must support that redirect.

Ask Tron to connect an account using `google.auth_url("work")`. Open the returned
link and approve access. If you open it on the Tron machine, the local callback
completes the connection. If you approve on another device, provide the returned
redirect URL or authorization code to Tron for `google.finish_auth(code, "work")`.
Pending links expire after ten minutes.

Tokens are stored in `state/google/`. Most methods accept an `account` label or
email address. With multiple accounts, pass one explicitly or set
`GOOGLE_DEFAULT_ACCOUNT` in plugin secrets. `GOOGLE_AUTH_PORT` overrides port
8931 and must match the OAuth redirect configuration.

### Scheduler

Schedules queue messages for Tron to act on; keep Tron running for timely
delivery. They are stored in `state/scheduler.json`. Times use the host machine's
local timezone.

Examples of calls the model can make:

```python
scheduler.schedule("Remind the user to check the build", in_minutes=10)
scheduler.schedule("Send the daily status", daily_at="09:00", catch_up=True)
scheduler.schedule("Review the week", weekly_at="fri 16:00")
print(scheduler.list())
```

Other options include `at`, `in_hours`, `in_days`, `every_minutes`, `every_hours`,
`every_days`, `monthly_at`, and `yearly_at`. Pass exactly one schedule option.
Use `callback_id` to choose an ID and `scheduler.cancel(id)` to remove it.

`catch_up=False` skips occurrences missed by more than the two-minute grace
period. `catch_up=True` delivers a missed callback once, collapsing missed
occurrences into one run. A one-shot callback is disabled after being handled.

## Context and memory

- `done_with(["0", "1"])` removes messages from the active prompt, preserving
  them in the append-only session log.
- `read("0")` retrieves a message, including a compacted one. Reading a compacted
  image restores it to the active prompt.
- `view_image(path)` adds a local image for the model to see on its next turn.
- The global memory file is `memory/global.md` in the same repository directory
  as `context.py`. It is read on each prompt build. Run Tron from the repository
  directory so generated code writes to the same location.

Images remain references to files on disk; moving or deleting those files makes
the corresponding image unavailable on later turns. Plain-text model responses
that end a turn are logged as diagnostic `model_raw` records, outside the active
context.

## Configuration and operation

| Setting | Location | Default / effect |
| --- | --- | --- |
| `MODEL` | `tronsecrets.py` | Model ID used for completions. |
| `MAX_MODEL_TURNS` | `tronsecrets.py` | `512` model responses per run. |
| `NATIVE_TOOL_CALLS` | `tronsecrets.py` | `True`; set `False` for models without native tool support. Code blocks work in either mode. Restart after changes. |
| `TRON_LLM_TIMEOUT` | Environment | `180` seconds per API request. |
| `TRON_LLM_MAX_RETRIES` | Environment | `2` SDK retries. |
| `TRON_DEBUG` | Environment | Set to `1` to print prompts and responses. |
| `TRON_PYTHON` | Environment, PM2 only | Python interpreter; defaults to `python`. |

The displayed cost is a rough estimate using fixed rates in `llm.py`, not actual
billing usage. Debug output can include message content and image data.

Every completed API response also writes diagnostics to
`state/llm_responses.jsonl`: requested and returned model, response/request IDs,
finish reasons (including provider-specific fields), token usage, latency, and
any returned reasoning, refusal, or tool-call fields. Main answer text is replaced
with its length and empty/null flags. Request logging records message roles,
text lengths, and image counts, without prompt contents or API keys. This file
stays outside the model's context. Reasoning and tool arguments can contain
private conversation data, so treat it like the session log.

The API prompt starts with system instructions, followed by active conversation
messages in order. Previous model replies use the assistant role; incoming
messages and clearly labeled execution feedback use the user role. New model
records retain the original response; older code-only records are reconstructed
as Python fences. Images stay attached to their originating message.

A harness-generated index at the end maps conversation positions to immutable
session IDs, sources, and timestamps. The model can use `done_with()` on its own
previous messages without adding headers or inventing IDs. The index itself is
not a session message and cannot be compacted. The model learns its current
reply's assigned ID on its next turn.

The index and token/cost estimate are appended after the conversation so their
updates do not change the existing prefix. Eviction, restoration, edits to
persistent memory, or plugin changes can still change that prefix. Actual cache
reuse depends on the provider; response diagnostics retain any reported cache
usage. `TRON_DEBUG=1` prints the exact assembled request. `context.build()` remains
a legacy flat diagnostic view; the harness uses `context.build_messages()`.

For a background deployment, `ecosystem.config.js` supplies a PM2 process
definition. Disable the terminal plugin for unattended operation so end of
console input does not shut down the harness. Set `TRON_PYTHON` to the intended
interpreter, create `state/`, and start it with:

```powershell
pm2 start ecosystem.config.js
pm2 logs tron
```

PM2 logs go to `state/tron-out.log` and `state/tron-err.log`.

## Development

Run collected tests from the repository directory:

```powershell
python -m pytest -q
```

This workspace also has a separate test directory alongside the repository;
running the same command from its parent includes both suites. Some older test
files contain standalone `main()` checks that pytest does not collect. Those
that call `load_plugins()` start real plugin integrations, so inspect them before
running against configured accounts.

To add a plugin, create `plugins/example.py`:

```python
def harnessStartup(api):
    # Optional startup hook; use api.insert_plugin_msg("example", content)
    # to queue incoming messages.
    pass


def say(text: str) -> str:
    print(text)
    return "sent"
```

Public functions defined in that module become model-callable methods through
IPC. Names beginning with `_`, imported functions, lambdas, `harnessStartup`, and
`deliver` are excluded. See `plugins/base.py` for the startup API and
`context.py` for prompt construction.
