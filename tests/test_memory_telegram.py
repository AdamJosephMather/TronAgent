"""Memory paths and Telegram authorization, with no live service calls."""

import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import context
import sandbox


@pytest.fixture
def telegram(monkeypatch):
    spec = importlib.util.spec_from_file_location("test_telegram_plugin", os.path.join(ROOT, "plugins", "telegram.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_ALLOWED_USER_IDS", frozenset({123}))
    monkeypatch.setattr(mod, "_TOKEN", "test-token")
    monkeypatch.setattr(mod, "_call", lambda *a, **kw: pytest.fail("Unexpected API call"))
    return mod


def update(user=123, chat_type="private", chat_id=None, edited=False, photo=False):
    msg = {"from": {"id": user, "is_bot": False},
           "chat": {"id": user if chat_id is None else chat_id, "type": chat_type}}
    msg.update({"photo": [{"file_id": "test"}], "caption": "look"} if photo else {"text": "hello"})
    return {"update_id": 1, "edited_message" if edited else "message": msg}


@pytest.mark.parametrize("edited", [False, True])
def test_allowed_private_text(telegram, edited):
    received = []
    telegram._callback = received.append
    telegram._handle_update(update(edited=edited))
    assert received == ["hello"]
    assert telegram._current_chat() == 123


@pytest.mark.parametrize("message", [update(user=456), update(chat_type="group", chat_id=-1),
                                    update(chat_type="supergroup", chat_id=-2),
                                    update(chat_id=456), update(user=456, edited=True),
                                    update(user=456, photo=True),
                                    {"update_id": 1, "message": {"text": "no sender"}}])
def test_rejected_messages_have_no_effect(telegram, monkeypatch, message):
    telegram._remember_chat(123)
    telegram._callback = lambda *a: pytest.fail("Unauthorized callback")
    monkeypatch.setattr(telegram, "_download_photo", lambda *a: pytest.fail("Unauthorized download"))
    telegram._handle_update(message)
    assert telegram._current_chat() == 123


def test_allowed_photo(telegram, monkeypatch):
    received = []
    telegram._callback = received.append
    monkeypatch.setattr(telegram, "_download_photo", lambda *a: "photo.jpg")
    telegram._handle_update(update(photo=True))
    assert received == [{"text": "look", "image": "photo.jpg"}]


@pytest.mark.parametrize("values", [[], "123", [True], ["123"], [-123], [123, "bad"]])
def test_invalid_or_empty_allowlist_denies_all(telegram, monkeypatch, values):
    monkeypatch.setattr(telegram.pluginsecrets, "TELEGRAM_ALLOWED_USER_IDS", values, raising=False)
    assert telegram._load_allowed_user_ids() == frozenset()


def test_missing_allowlist_denies_all(telegram, monkeypatch):
    monkeypatch.delattr(telegram.pluginsecrets, "TELEGRAM_ALLOWED_USER_IDS", raising=False)
    assert telegram._load_allowed_user_ids() == frozenset()


def test_valid_allowlist(telegram, monkeypatch):
    monkeypatch.setattr(telegram.pluginsecrets, "TELEGRAM_ALLOWED_USER_IDS", [123, 456], raising=False)
    assert telegram._load_allowed_user_ids() == frozenset({123, 456})


def test_outbound_restricted(telegram, monkeypatch, tmp_path):
    assert "not allowlisted" in telegram.say("hello", chat_id=456)
    assert "not allowlisted" in telegram.send_photo("unused.jpg", chat_id=456)
    calls = []
    monkeypatch.setattr(telegram, "_call", lambda *a, **kw: calls.append((a, kw)))
    assert telegram.say("hello", chat_id=123) == "sent"
    assert calls[0][1]["chat_id"] == 123


def test_memory_uses_repository_directory(tmp_path, monkeypatch):
    assert context.MEMORY_DIR == os.path.join(ROOT, "memory")
    memory_file = tmp_path / "global.md"
    monkeypatch.setattr(context, "GLOBAL_MEMORY", str(memory_file))
    memory_file.write_text("remember this", encoding="utf-8")
    assert context._read_global_memory() == "remember this"
    memory_file.write_text("updated memory", encoding="utf-8")
    assert context._read_global_memory() == "updated memory"


def test_worker_cwd_is_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = sandbox.run("import os; print(os.getcwd())", lambda *a: "")
    assert result["error"] is None, result
    assert result["output"].strip() == ROOT
