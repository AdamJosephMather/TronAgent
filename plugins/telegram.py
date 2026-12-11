"""Telegram plugin: chat with Tron via a Telegram bot.

Setup:
- Create a bot with @BotFather, set TELEGRAM_BOT_TOKEN in the environment.
- Message the bot; Tron replies in the same chat.

Uses long polling (no public webhook URL needed). While the harness is
'thinking' or 'running', a background thread keeps the chat's typing
indicator on.

Note: Telegram's Bot API does not expose read receipts to bots, so there
is no "user read your message" signal available here.
"""

import os
import threading
import time

import requests
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pluginhelpers import pluginsecrets

_TOKEN = pluginsecrets.TELEGRAM_BOT_TOKEN
_API_BASE = f"https://api.telegram.org/bot{_TOKEN}" if _TOKEN else None

_callback = None
_api = None

_last_chat_id = None
_chat_lock = threading.Lock()

_state = "idle"
_state_lock = threading.Lock()
_poll_offset = None


# ------------------------------------------------------------- telegram API

def _call(method: str, **payload):
    """Call the Telegram Bot API. Returns the parsed 'result' or raises."""
    r = requests.post(f"{_API_BASE}/{method}", json=payload, timeout=40)
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"telegram {method} failed: {data.get('description', data)}")
    return data.get("result")


def _remember_chat(chat_id):
    global _last_chat_id
    with _chat_lock:
        _last_chat_id = chat_id


def _current_chat():
    with _chat_lock:
        return _last_chat_id


# ------------------------------------------------------------------ threads

def _poll_loop():
    """Long-poll getUpdates; forward user messages to Tron."""
    global _poll_offset
    while True:
        try:
            params = {"timeout": 30}
            if _poll_offset is not None:
                params["offset"] = _poll_offset
            r = requests.get(f"{_API_BASE}/getUpdates", params=params, timeout=45)
            for update in r.json().get("result", []):
                _poll_offset = update["update_id"] + 1
                msg = update.get("message") or update.get("edited_message")
                if not msg or "text" not in msg:
                    continue
                _remember_chat(msg["chat"]["id"])
                if _callback:
                    _callback(msg["text"])
        except Exception as e:
            print(f"[telegram] poll error: {e}")
            time.sleep(3)


def _typing_loop():
    """Keep the typing indicator on while Tron is thinking or running."""
    while True:
        with _state_lock:
            active = _state in ("thinking", "running")
        chat_id = _current_chat()
        if active and chat_id:
            try:
                _call("sendChatAction", chat_id=chat_id, action="typing")
            except Exception:
                pass  # chat may be unreachable; keep trying
        time.sleep(4)


# --------------------------------------------------------------- contract

def harnessStartup(api):
    global _callback, _api
    _api = api
    _callback = lambda msg: api.insert_plugin_msg("telegram", msg)

    api.on_state_change(_on_state_change)

    if not _TOKEN:
        print("[telegram] TELEGRAM_BOT_TOKEN not set; plugin inactive")
        return

    # verify the token works before starting threads
    try:
        me = _call("getMe")
        print(f"[telegram] connected as @{me.get('username')}")
    except Exception as e:
        print(f"[telegram] token check failed: {e}")
        return

    threading.Thread(target=_poll_loop, daemon=True).start()
    threading.Thread(target=_typing_loop, daemon=True).start()


def _on_state_change(new_state: str):
    global _state
    with _state_lock:
        _state = new_state


def say(text: str, chat_id: int = None) -> str:
    """Model-facing: send a message to a Telegram chat.

    chat_id defaults to the most recently active chat. Returns "sent" or an
    "ERROR: ..." string.
    """
    if not _TOKEN:
        return "ERROR: telegram plugin is not configured (TELEGRAM_BOT_TOKEN unset in secrets.py)"
    target = chat_id if chat_id is not None else _current_chat()
    if target is None:
        return "ERROR: no known chat yet; nobody has messaged the bot"
    try:
        _call("sendMessage", chat_id=target, text=text)
        return "sent"
    except Exception as e:
        return f"ERROR: {e}"
