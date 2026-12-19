"""Append-only message log with immutable ids and reversible compaction.

done_with() does not delete anything; it adds ids to an eviction set.
read() can always bring content back.

Persistence: every mutation is appended as one JSON line to a .jsonl event
log ({"t": "msg", ...} / {"t": "evict", "ids": [...]}). On startup the log is
replayed to reconstruct full state, so a restart inherits the conversation.
"""

import json
import os
import time


class Session:
    def __init__(self, path: str = None):
        self._path = path
        self._messages = []          # list of dicts: {id, from, sent_at, content}
        self._next_id = 0
        self._evicted = set()
        if path and os.path.exists(path):
            self._load()

    # ---------------------------------------------------------- persistence

    def _append(self, record: dict):
        if not self._path:
            return
        # OneDrive (or antivirus) can hold a brief lock on the file; retry a
        # few times before giving up rather than losing the record / crashing
        # the harness mid-turn.
        last_err = None
        for _ in range(5):
            try:
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                return
            except OSError as e:
                last_err = e
                time.sleep(0.5)
        raise last_err

    def _load(self):
        with open(self._path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[session] skipping corrupt line {lineno} in {self._path}")
                    continue
                if rec.get("t") == "msg":
                    self._messages.append(rec)
                    self._next_id = max(self._next_id, int(rec["id"]) + 1)
                elif rec.get("t") == "evict":
                    self._evicted.update(str(i) for i in rec.get("ids", []))
                elif rec.get("t") == "restore":
                    self._evicted.difference_update(str(i) for i in rec.get("ids", []))

    # -------------------------------------------------------------- messages

    def add(self, sender: str, content) -> str:
        """Append a message. content may be a str or a dict. Returns the id."""
        msg = {
            "t": "msg",
            "id": str(self._next_id),
            "from": sender,
            "sent_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "content": content,
        }
        self._next_id += 1
        self._messages.append(msg)
        self._append(msg)
        return msg["id"]

    def get(self, msg_id: str):
        for m in self._messages:
            if m["id"] == str(msg_id):
                return m
        return None

    def active(self):
        """Messages currently included in the prompt (not compacted away)."""
        return [m for m in self._messages if m["id"] not in self._evicted]

    MAX_NOTE_CHARS = 1500

    def validate_note(self, note) -> str:
        """done_with(ids, note) requires a note. Raises ValueError if unusable."""
        if not isinstance(note, str) or not note.strip():
            raise ValueError(
                "done_with(ids, note) needs a non-empty note saying what the evicted "
                "messages contained or did - the note is the only trace left in context."
            )
        note = note.strip()
        if len(note) > self.MAX_NOTE_CHARS:
            raise ValueError(
                f"note too long ({len(note)} chars; max {self.MAX_NOTE_CHARS}). It is a "
                "breadcrumb, not an index of what you removed: enough to stop you "
                "repeating an action, not a copy of the content."
            )
        return note

    def evict(self, ids, note) -> tuple[list, list, str]:
        """done_with(ids, note). Returns (evicted_ids, unknown_ids, note_id).

        Nothing is evicted unless the note validates, and the note is appended
        as a real message (from='compaction') so it survives restarts and stays
        visible to the model after the evicted messages are gone.
        """
        note = self.validate_note(note)
        if isinstance(ids, str):
            ids = [ids]
        evicted, unknown = [], []
        for i in ids:
            i = str(i)
            if self.get(i) is None:
                unknown.append(i)
            else:
                self._evicted.add(i)
                self._append({"t": "evict", "ids": [i]})
                evicted.append(i)
        note_id = None
        if evicted:
            note_id = self.add("compaction", {"note": note, "evicted_ids": evicted})
        return evicted, unknown, note_id

    def restore(self, msg_id: str) -> bool:
        """Undo an eviction, putting the message back in the active context.

        Returns True if something was actually restored. Used by read() when
        the model asks for an image message it compacted away: the image has
        to be re-shown, not just handed back as a path.
        """
        i = str(msg_id)
        if i not in self._evicted:
            return False
        self._evicted.discard(i)
        self._append({"t": "restore", "ids": [i]})
        return True

    def is_evicted(self, msg_id: str) -> bool:
        return str(msg_id) in self._evicted

    # ------------------------------------------------- non-context logging

    def log_model_raw(self, raw: str):
        """Record a model response that produced no executable code.

        Written to the event log with t='model_raw', which _load() ignores:
        it is a diagnostic trace only and deliberately never re-enters the
        model's context. Keeps silent turn-ends (e.g. the model replied in
        prose instead of a python block) from being invisible.
        """
        self._append({
            "t": "model_raw",
            "sent_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "content": raw,
        })
