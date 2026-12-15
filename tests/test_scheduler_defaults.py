"""Scheduler seeds default callbacks only into a brand-new database."""
import importlib.util, json, os, time
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(tmp_path, name="sched_under_test"):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "plugins", "scheduler.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.STATE_PATH = str(tmp_path / "scheduler.json")
    mod.TICK_SECONDS = 3600
    return mod


class API:
    def __init__(self):
        self.msgs = []

    def insert_plugin_msg(self, src, text):
        self.msgs.append(text)


def _stop(mod):
    pass  # daemon thread; harmless for a short test


def test_fresh_db_gets_daily_consolidation(tmp_path):
    mod = load(tmp_path)
    mod.harnessStartup(API())
    state = json.loads(open(mod.STATE_PATH).read())
    assert list(state) == ["daily-consolidation"]
    rec = state["daily-consolidation"]
    assert rec["kind"] == "daily" and rec["spec"] == {"hh": 0, "mm": 0}
    assert rec["catch_up"] is True
    assert "memory/global.md" in rec["message"]


def test_cancel_survives_restart(tmp_path):
    mod = load(tmp_path, "sched_a")
    mod.harnessStartup(API())
    assert mod.cancel("daily-consolidation").startswith("cancelled")
    mod2 = load(tmp_path, "sched_b")
    mod2.harnessStartup(API())
    assert json.loads(open(mod2.STATE_PATH).read()) == {}


def test_existing_db_is_not_reseeded(tmp_path):
    mod = load(tmp_path)
    rec = {"id": "mine", "message": "hi", "kind": "daily", "spec": {"hh": 9, "mm": 0},
           "catch_up": False, "created": time.time(), "next_fire": time.time() + 3600,
           "last_seen": None, "enabled": True, "fired_count": 0}
    open(mod.STATE_PATH, "w").write(json.dumps({"mine": rec}))
    mod2 = load(tmp_path, "sched_c")
    mod2.harnessStartup(API())
    assert list(json.loads(open(mod2.STATE_PATH).read())) == ["mine"]
