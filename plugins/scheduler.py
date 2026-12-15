"""Scheduler plugin: timed callbacks for the model.

The model registers callbacks via schedule(); a background thread checks for
due callbacks every second and, when one fires, inserts a message into Tron
containing the message text the model set at registration time.

Schedule kinds:
- once:       at="2026-12-25 09:00" or in_minutes/in_hours/in_days
- interval:   every_minutes / every_hours / every_days
- daily:      daily_at="09:00"
- weekly:     weekly_at="mon 09:00"
- monthly:    monthly_at="15 09:00"
- yearly:     yearly_at="dec 25 09:00" or "12-25 09:00"

Missed-callback policy (per callback, `catch_up`):
- catch_up=False: if a scheduled time passed while Tron was offline, skip it
  and wait for the next occurrence.
- catch_up=True:  run it once as soon as Tron can. N missed occurrences are
  collapsed into a single fire (the message notes how many were missed).

State persists in state/scheduler.json across restarts.
"""

import builtins
import calendar
import json
import os
import threading
import time
import traceback
from datetime import datetime, timedelta

STATE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state", "scheduler.json"
)

TICK_SECONDS = 1.0        # how often the scheduler checks for due callbacks
MISSED_GRACE = 120        # a due time within this many seconds counts as "on time"
_MAX_OCCURRENCES = 100000  # safety cap when counting missed runs

_api = None
_lock = threading.RLock()
_state = {}  # callback_id -> record


_HELP = """scheduler.schedule(message, ...) registers a callback. When it fires,
Tron receives a message containing `message` (the text YOU set). Options:

  message         str (required) - the message Tron receives when the callback fires.
  callback_id     str - name for the callback (auto-generated if omitted).
  catch_up        bool - if a scheduled time passed while Tron was offline:
                  True  = run it once when Tron can (missed runs are collapsed
                          into ONE fire, with a note of how many were missed)
                  False = skip missed runs, wait for the next one. Default False.

Pick exactly ONE schedule:
  at="YYYY-MM-DD HH:MM"     once, at a specific date/time
  in_minutes=N / in_hours=N / in_days=N   once, relative to now
  every_minutes=N / every_hours=N / every_days=N   repeating interval
  daily_at="09:00"          every day at that time
  weekly_at="mon 09:00"     every week (weekday + time)
  monthly_at="15 09:00"     every month on that day (day clamped to month length)
  yearly_at="dec 25 09:00"  every year ("dec 25 09:00" or "12-25 09:00")

Other functions: scheduler.list() shows callbacks and next fire times,
scheduler.cancel(callback_id) removes one, scheduler.help() shows this text.
All functions return a status string."""


# ------------------------------------------------------------- parsing helpers

_WEEKDAYS = {
    "mon": 0, "monday": 0, "tue": 1, "tuesday": 1, "wed": 2, "wednesday": 2,
    "thu": 3, "thursday": 3, "fri": 4, "friday": 4, "sat": 5, "saturday": 5,
    "sun": 6, "sunday": 6,
}
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_hhmm(s):
    parts = str(s).strip().split(":")
    if len(parts) not in (2, 3) or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"bad time {s!r}, expected HH:MM")
    hh, mm = int(parts[0]), int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"time out of range: {s!r}")
    return hh, mm


def _parse_weekly(s):
    # "mon 09:00", "monday=09:00", "fri, 17:30"
    s = str(s).strip().lower().replace(",", " ").replace("=", " ")
    parts = s.split()
    if len(parts) != 2 or parts[0] not in _WEEKDAYS:
        raise ValueError(f"bad weekly spec {s!r}, expected e.g. 'mon 09:00'")
    hh, mm = _parse_hhmm(parts[1])
    return _WEEKDAYS[parts[0]], hh, mm


def _parse_monthly(s):
    # "15 09:00" or "15" (defaults to 09:00)
    s = str(s).strip().lower()
    parts = s.split()
    if len(parts) == 1:
        day, hhmm = parts[0], "09:00"
    elif len(parts) == 2:
        day, hhmm = parts
    else:
        raise ValueError(f"bad monthly spec {s!r}, expected e.g. '15 09:00'")
    if not day.isdigit() or not (1 <= int(day) <= 31):
        raise ValueError(f"bad day in monthly spec {s!r}")
    hh, mm = _parse_hhmm(hhmm)
    return int(day), hh, mm


def _parse_yearly(s):
    # "dec 25 09:00", "dec 25", "12-25 09:00", "12-25"
    s = str(s).strip().lower().replace(",", " ").replace(" at ", " ")
    parts = s.split()
    month = day = None
    hhmm = "09:00"
    if len(parts) == 3:
        month, day_s, hhmm = parts
        if month[:3] in _MONTHS:
            month = _MONTHS[month[:3]]
        elif not month.isdigit():
            raise ValueError(f"bad month in yearly spec {s!r}")
        else:
            month = int(month)
        day = int(day_s)
    elif len(parts) == 2:
        if "-" in parts[0]:
            m, d = parts[0].split("-")
            month, day, hhmm = int(m), int(d), parts[1]
        else:
            raise ValueError(f"bad yearly spec {s!r}, expected e.g. 'dec 25 09:00'")
    else:
        raise ValueError(f"bad yearly spec {s!r}, expected e.g. 'dec 25 09:00'")
    if not (1 <= month <= 12) or not (1 <= day <= 31):
        raise ValueError(f"month/day out of range in {s!r}")
    hh, mm = _parse_hhmm(hhmm)
    return month, day, hh, mm


def _parse_at(s):
    s = str(s).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"bad date {s!r}, expected 'YYYY-MM-DD HH:MM'")


# ----------------------------------------------------------- occurrence math

def _clamp_day(year, month, day):
    return min(day, calendar.monthrange(year, month)[1])


def _advance(rec, after):
    """First scheduled occurrence strictly after `after` (naive local dt)."""
    kind, spec = rec["kind"], rec["spec"]
    if kind == "interval":
        return after + timedelta(seconds=spec["seconds"])
    if kind == "daily":
        cand = after.replace(hour=spec["hh"], minute=spec["mm"], second=0, microsecond=0)
        return cand if cand > after else cand + timedelta(days=1)
    if kind == "weekly":
        cand = after.replace(hour=spec["hh"], minute=spec["mm"], second=0, microsecond=0)
        cand += timedelta(days=(spec["weekday"] - cand.weekday()) % 7)
        return cand if cand > after else cand + timedelta(days=7)
    if kind == "monthly":
        year, month = after.year, after.month
        for _ in range(36):
            cand = datetime(year, month, _clamp_day(year, month, spec["day"]),
                            spec["hh"], spec["mm"])
            if cand > after:
                return cand
            month += 1
            if month > 12:
                month, year = 1, year + 1
        raise RuntimeError("monthly advance failed")  # unreachable
    if kind == "yearly":
        for year in (after.year, after.year + 1):
            cand = datetime(year, spec["month"], _clamp_day(year, spec["month"], spec["day"]),
                            spec["hh"], spec["mm"])
            if cand > after:
                return cand
        raise RuntimeError("yearly advance failed")  # unreachable
    raise ValueError(f"unknown schedule kind {kind!r}")


def _due_occurrences(rec, now):
    """Scheduled occurrences in (last seen, now]. Empty list = nothing due."""
    if rec["kind"] == "once":
        due = datetime.fromtimestamp(rec["next_fire"])
        return [due] if due <= now else []
    base = datetime.fromtimestamp(rec.get("last_seen") or rec["created"])
    occ = []
    while len(occ) < _MAX_OCCURRENCES:
        t = _advance(rec, base)
        if t > now:
            break
        occ.append(t)
        base = t
    return occ


# ------------------------------------------------------------------ firing

def _fire(rec, note=None):
    """Insert the model's message into Tron. Called with _lock held."""
    rec["fired_count"] = rec.get("fired_count", 0) + 1
    text = f"[scheduler] callback '{rec['id']}' fired at {datetime.now():%Y-%m-%d %H:%M}."
    if note:
        text += f" ({note})"
    text += f"\n{rec['message']}"
    try:
        _api.insert_plugin_msg("scheduler", text)
    except Exception:
        print(f"[scheduler] failed to deliver callback '{rec['id']}':\n{traceback.format_exc()}")


def _check(now):
    """Fire anything due. Called every tick."""
    with _lock:
        changed = False
        for rec in builtins.list(_state.values()):
            if not rec.get("enabled", True):
                continue
            occ = _due_occurrences(rec, now)
            if not occ:
                continue
            due, n = occ[-1], len(occ)
            on_time = (now - due).total_seconds() <= MISSED_GRACE

            if rec["kind"] == "once":
                rec["enabled"] = False
                rec["last_seen"] = due.timestamp()
                if on_time or rec.get("catch_up"):
                    _fire(rec, None if on_time else "missed while Tron was offline")
                changed = True
                continue

            next_dt = _advance(rec, due)
            rec["next_fire"] = next_dt.timestamp()
            rec["last_seen"] = due.timestamp()

            if on_time or rec.get("catch_up"):
                note = None
                if not on_time:
                    note = (f"{n} scheduled run(s) were missed while Tron was offline"
                            " — collapsed into this single run")
                elif n > 1:
                    note = f"{n} occurrences elapsed; firing once"
                _fire(rec, note)
            # else: missed and catch_up is False -> silently skip to next_dt
            changed = True
        if changed:
            _save()


def _loop():
    while True:
        try:
            _check(datetime.now())
        except Exception:
            print(f"[scheduler] tick failed:\n{traceback.format_exc()}")
        time.sleep(TICK_SECONDS)


# ------------------------------------------------------------- persistence

def _save():
    """Write state to disk. Caller holds _lock."""
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_state, f, indent=1)
    for attempt in range(5):  # os.replace can hit AV/OneDrive locks on Windows
        try:
            os.replace(tmp, STATE_PATH)
            return
        except OSError:
            time.sleep(0.1)
    with open(STATE_PATH, "w", encoding="utf-8") as f:  # fallback: plain write
        json.dump(_state, f, indent=1)


def _load():
    """Read state from disk. Returns True if a state file was present."""
    global _state
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            _state = json.load(f)
        return True
    except FileNotFoundError:
        _state = {}
        return False
    except Exception:
        print(f"[scheduler] could not read {STATE_PATH}:\n{traceback.format_exc()}")
        _state = {}
        return True  # present but unreadable: never re-seed over it


# ------------------------------------------------------- default routines

_DAILY_CONSOLIDATION_MSG = """DAILY CONSOLIDATION (fires daily at 00:00). SILENT pass - send NO message to the user.
If memory/consolidation.md exists in this instance, follow it exactly and stop here.
Otherwise follow these steps:

0) DEFER IF MID-CONVERSATION. If the most recent user message is within ~30 minutes of now,
   do NOT consolidate. Schedule a one-shot callback ~30 min out (callback_id like
   `defer-YYYYMMDD-HHMM`) with these same instructions, and stay silent.
1) WRITE FIRST. Append a dated section to memory/daily/YYYY-MM-DD.md: what happened, decisions
   made, what changed, what is still open. Update the relevant project file in memory/
   (accounts, ops, plugins, gotchas, personal, or a new memory/<project>.md). Update
   memory/tasks.md with anything open, promised, or awaiting the user. The day must be
   reconstructable from memory/, not from context.
2) BREADCRUMBS. Make sure memory/global.md indexes it: a new file gets a line in its
   'Memory files' section, an important new fact gets a line in the relevant section.
   Rule: if it could not be FOUND later, it does not exist.
3) EVICT SECOND, only after writing. Keep the last few turns and anything with an OPEN LOOP
   (a question you asked, a pending decision, something you said you would do later). Evict
   your own python_output echoes, read-only command output, failed attempts and completed
   threads whose outcome is written down.
4) STAY SILENT. Never evict anything not already written down. Lossy is the point.
   If a step fails, note it in memory/daily/ and stay silent anyway."""

# Seeded ONCE, when the scheduler database is first created. After that they are
# ordinary callbacks: an agent (or the user) can cancel or edit them with
# scheduler.cancel() / scheduler.schedule(), and they stay gone across restarts.
DEFAULT_CALLBACKS = [
    {
        "callback_id": "daily-consolidation",
        "message": _DAILY_CONSOLIDATION_MSG,
        "daily_at": "00:00",
        "catch_up": True,
    },
]


def _seed_defaults():
    """Register the default routines into a brand-new database. Returns count."""
    seeded = 0
    for spec in DEFAULT_CALLBACKS:
        res = schedule(**dict(spec))
        if res.startswith("ERROR"):
            print(f"[scheduler] could not seed default callback: {res}")
        else:
            seeded += 1
    return seeded


# ------------------------------------------------------------ model-facing

def help() -> str:
    """Model-facing: usage instructions for the scheduler."""
    return _HELP


def schedule(message: str, at: str = None, in_minutes: float = None, in_hours: float = None,
             in_days: float = None, every_minutes: float = None, every_hours: float = None,
             every_days: float = None, daily_at: str = None, weekly_at: str = None,
             monthly_at: str = None, yearly_at: str = None, callback_id: str = None,
             catch_up: bool = False) -> str:
    """Model-facing: register a callback. See scheduler.help() for options.

    When the callback fires, Tron receives `message`. catch_up=True runs a
    callback once (collapsed to a single fire) if its time passed while Tron
    was offline; False skips missed runs.
    """
    now = datetime.now()
    kind, spec, next_fire = None, None, None

    kinds = [at, daily_at, weekly_at, monthly_at, yearly_at,
             in_minutes, in_hours, in_days, every_minutes, every_hours, every_days]
    if sum(1 for k in kinds if k is not None) != 1:
        return "ERROR: give exactly one schedule option (see scheduler.help())"
    if not isinstance(message, str) or not message.strip():
        return "ERROR: message must be a non-empty string"

    try:
        if daily_at is not None:
            hh, mm = _parse_hhmm(daily_at)
            kind, spec = "daily", {"hh": hh, "mm": mm}
            next_fire = _advance({"kind": kind, "spec": spec}, now).timestamp()
        elif weekly_at is not None:
            wd, hh, mm = _parse_weekly(weekly_at)
            kind, spec = "weekly", {"weekday": wd, "hh": hh, "mm": mm}
            next_fire = _advance({"kind": kind, "spec": spec}, now).timestamp()
        elif monthly_at is not None:
            day, hh, mm = _parse_monthly(monthly_at)
            kind, spec = "monthly", {"day": day, "hh": hh, "mm": mm}
            next_fire = _advance({"kind": kind, "spec": spec}, now).timestamp()
        elif yearly_at is not None:
            mo, day, hh, mm = _parse_yearly(yearly_at)
            kind, spec = "yearly", {"month": mo, "day": day, "hh": hh, "mm": mm}
            next_fire = _advance({"kind": kind, "spec": spec}, now).timestamp()
        elif at is not None:
            kind, next_fire = "once", _parse_at(at).timestamp()
            if next_fire <= time.time():
                return f"ERROR: 'at' time {at} is in the past"
        elif in_minutes is not None or in_hours is not None or in_days is not None:
            secs = ((in_minutes or 0) * 60 + (in_hours or 0) * 3600 + (in_days or 0) * 86400)
            if secs <= 0:
                return "ERROR: in_* delay must be positive"
            kind, next_fire = "once", time.time() + secs
        else:  # every_minutes / every_hours / every_days
            secs = ((every_minutes or 0) * 60 + (every_hours or 0) * 3600
                    + (every_days or 0) * 86400)
            if secs <= 0:
                return "ERROR: every_* interval must be positive"
            kind, spec, next_fire = "interval", {"seconds": secs}, time.time() + secs
    except ValueError as e:
        return f"ERROR: {e}"

    with _lock:
        cb_id = callback_id or f"cb_{int(time.time() * 1000) % 10**8}"
        if cb_id in _state:
            return f"ERROR: callback '{cb_id}' already exists; cancel it first"
        _state[cb_id] = {
            "id": cb_id,
            "message": message,
            "kind": kind,
            "spec": spec,
            "catch_up": bool(catch_up),
            "created": time.time(),
            "next_fire": next_fire,
            "last_seen": None,
            "enabled": True,
            "fired_count": 0,
        }
        _save()
    return (f"scheduled '{cb_id}' ({kind}), next fire at "
            f"{datetime.fromtimestamp(next_fire):%Y-%m-%d %H:%M}, catch_up={bool(catch_up)}")


def cancel(callback_id: str) -> str:
    """Model-facing: remove a callback by id."""
    with _lock:
        if callback_id not in _state:
            return f"ERROR: no callback '{callback_id}'. Existing: {builtins.list(_state)}"
        del _state[callback_id]
        _save()
    return f"cancelled '{callback_id}'"


def list() -> str:
    """Model-facing: show all callbacks and when each next fires."""
    with _lock:
        if not _state:
            return "(no scheduled callbacks)"
        lines = []
        for rec in _state.values():
            state = "active" if rec.get("enabled", True) else "done"
            nxt = (f"{datetime.fromtimestamp(rec['next_fire']):%Y-%m-%d %H:%M}"
                   if rec.get("next_fire") else "-")
            detail = ", ".join(f"{k}={v}" for k, v in (rec.get("spec") or {}).items())
            lines.append(
                f"- {rec['id']} [{state}]: {rec['kind']}({detail})"
                f" next={nxt} fired={rec.get('fired_count', 0)}"
                f" catch_up={rec.get('catch_up', False)} message={rec['message']!r}"
            )
        return "\n".join(lines)


# ------------------------------------------------------------------ harness

def harnessStartup(api):
    global _api
    _api = api
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    fresh = not _load()
    if fresh:
        n = _seed_defaults()
        print(f"[scheduler] fresh database: seeded {n} default callback(s)")
    threading.Thread(target=_loop, daemon=True, name="scheduler").start()
    print(f"[scheduler] started with {len(_state)} callback(s)")
