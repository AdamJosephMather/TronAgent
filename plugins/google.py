"""Google plugin: Gmail + Google Calendar via OAuth 2.0, multi-account.

Setup (once, in Google Cloud Console):
1. Enable the Gmail API and the Google Calendar API for your project.
2. OAuth consent screen: External, add your test users, and make sure the
   scopes gmail.modify / gmail.send / calendar are included (they are added
   automatically when you use the auth URL below, but the consent screen must
   not be in "sensitive/restricted review" for test users to stick).
3. Credentials -> Create credentials -> OAuth client ID -> Desktop app.
4. Under "Authorized redirect URIs" add:  http://localhost:8931/callback
5. Put the client id/secret in plugins/pluginhelpers/pluginsecrets.py:
       GOOGLE_CLIENT_ID = "...apps.googleusercontent.com"
       GOOGLE_CLIENT_SECRET = "GOCSPX-..."
   Optional: GOOGLE_DEFAULT_ACCOUNT = "someone@gmail.com"
             GOOGLE_AUTH_PORT = 8931

Usage flow for a new account:
- Call auth_url(label) -> it returns a link. Send that link to the user
  (e.g. telegram.say(link)). They open it and approve.
- If they approve on the Tron machine itself, the local callback server
  catches the code and the account works immediately.
- If they approve from another device, the browser lands on a
  "can't reach localhost" page — the URL still contains ?code=... . They
  copy everything after "code=" (up to the &) and give it to Tron, which
  calls finish_auth(code, label).

Tokens live in state/google/<label>.json (gitignored) and are refreshed
automatically. If Google ever revokes a refresh token (invalid_grant), the
API calls return "ERROR: ... re-auth needed" — call auth_url() again with
the same label and repeat the click-through.

Every function takes account=None; that means GOOGLE_DEFAULT_ACCOUNT, or
the only account on file. account can be the label you chose at auth time
or the account's email address.
"""

import base64
import json
import os
import re
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from email.header import decode_header
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pluginhelpers import pluginsecrets

STATE_DIR = os.path.join(os.path.dirname(HERE), "state", "google")

TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"
CAL_API = "https://www.googleapis.com/calendar/v3"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",   # read, mark read/unread, trash
    "https://www.googleapis.com/auth/gmail.send",     # send / reply
    "https://www.googleapis.com/auth/calendar",       # read + write calendar
]

DEFAULT_PORT = 8931
REDIRECT_PATH = "/callback"
PENDING_TTL = 600          # seconds a pending auth stays valid
SERVER_IDLE_STOP = 120     # stop the callback server after this idle (no pending auths)

_lock = threading.RLock()
_pending = {}              # state -> {"label": str, "created": float}
_server = None             # ThreadingHTTPServer or None
_server_thread = None
_server_lock = threading.RLock()   # guards _server/_server_thread



# --------------------------------------------------------------- secrets/config

def _client_id():
    return getattr(pluginsecrets, "GOOGLE_CLIENT_ID", "") or ""


def _client_secret():
    return getattr(pluginsecrets, "GOOGLE_CLIENT_SECRET", "") or ""


def _auth_port():
    return int(getattr(pluginsecrets, "GOOGLE_AUTH_PORT", DEFAULT_PORT) or DEFAULT_PORT)


def _default_account():
    return getattr(pluginsecrets, "GOOGLE_DEFAULT_ACCOUNT", None) or None


# ------------------------------------------------------------------ token store

def _safe(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]", "_", label.strip())


def _token_path(label: str) -> str:
    return os.path.join(STATE_DIR, _safe(label) + ".json")


def _load_tokens(label: str):
    try:
        with open(_token_path(label), "r", encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        return None


def _save_tokens(data: dict):
    os.makedirs(STATE_DIR, exist_ok=True)
    path = _token_path(data["label"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _accounts():
    """[(label, tokens)] for every stored account."""
    out = []
    try:
        names = sorted(os.listdir(STATE_DIR))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(STATE_DIR, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            out.append((data.get("label", name[:-5]), data))
        except Exception:
            continue
    return out


def _resolve(account):
    """Pick a token record: explicit account, else default, else only one."""
    accts = _accounts()
    if not accts:
        raise RuntimeError("no Google accounts on file; call auth_url(label) first")
    if account:
        for label, data in accts:
            if label.lower() == account.lower() or data.get("email", "").lower() == account.lower():
                return label, data
        raise RuntimeError(
            f"no Google account '{account}'; known: {[l for l, _ in accts]}"
        )
    default = _default_account()
    if default:
        for label, data in accts:
            if label.lower() == default.lower() or data.get("email", "").lower() == default.lower():
                return label, data
        # fall through to single-account/default-missing
    if len(accts) == 1:
        return accts[0]
    raise RuntimeError(
        "multiple Google accounts and no default; pass account= "
        f"({[l for l, _ in accts]}) or set GOOGLE_DEFAULT_ACCOUNT in pluginsecrets"
    )


# ------------------------------------------------------------------- OAuth core

def _exchange_code(code: str, redirect_uri: str) -> dict:
    r = requests.post(TOKEN_URL, data={
        "client_id": _client_id(),
        "client_secret": _client_secret(),
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
    }, timeout=30)
    data = r.json()
    if r.status_code != 200 or "access_token" not in data:
        raise RuntimeError(f"token exchange failed: {data}")
    return data


def _refresh(label: str, data: dict) -> dict:
    """Refresh access token; persists updated data. Raises on invalid_grant."""
    r = requests.post(TOKEN_URL, data={
        "client_id": _client_id(),
        "client_secret": _client_secret(),
        "refresh_token": data["refresh_token"],
        "grant_type": "refresh_token",
    }, timeout=30)
    out = r.json()
    if r.status_code != 200 or "access_token" not in out:
        if out.get("error") == "invalid_grant":
            raise PermissionError(
                f"account '{label}' refresh token is dead (revoked/expired); "
                "re-auth needed: call auth_url with the same label and send the user a new link"
            )
        raise RuntimeError(f"token refresh failed for '{label}': {out}")
    data["access_token"] = out["access_token"]
    data["expires_at"] = time.time() + int(out.get("expires_in", 3600)) - 60
    if out.get("refresh_token"):  # Google rarely rotates these; keep if sent
        data["refresh_token"] = out["refresh_token"]
    _save_tokens(data)
    return data


def _access_token(account):
    label, data = _resolve(account)
    if time.time() >= data.get("expires_at", 0) or not data.get("access_token"):
        data = _refresh(label, data)
    return label, data["access_token"]


def _gmail_get(path, account, params=None, retried=False):
    label, tok = _access_token(account)
    r = requests.get(f"{GMAIL_API}{path}", headers={"Authorization": f"Bearer {tok}"},
                     params=params, timeout=30)
    if r.status_code == 401 and not retried:
        _refresh(label, _load_tokens(label))
        return _gmail_get(path, label, params, retried=True)
    if r.status_code != 200:
        raise RuntimeError(f"gmail {path} failed ({r.status_code}): {r.text[:300]}")
    return r.json()


def _gmail_post(path, account, body=None, retried=False):
    label, tok = _access_token(account)
    r = requests.post(f"{GMAIL_API}{path}",
                      headers={"Authorization": f"Bearer {tok}",
                               "Content-Type": "application/json"},
                      json=body or {}, timeout=30)
    if r.status_code == 401 and not retried:
        _refresh(label, _load_tokens(label))
        return _gmail_post(path, label, body, retried=True)
    if r.status_code not in (200, 204):
        raise RuntimeError(f"gmail {path} failed ({r.status_code}): {r.text[:300]}")
    return r.json() if r.text else {}


def _cal_request(method, path, account, params=None, body=None, retried=False):
    label, tok = _access_token(account)
    url = f"{CAL_API}{path}"
    headers = {"Authorization": f"Bearer {tok}"}
    r = requests.request(method, url, headers=headers, params=params, json=body, timeout=30)
    if r.status_code == 401 and not retried:
        _refresh(label, _load_tokens(label))
        return _cal_request(method, path, label, params, body, retried=True)
    if r.status_code not in (200, 204):
        raise RuntimeError(f"calendar {path} failed ({r.status_code}): {r.text[:300]}")
    return r.json() if r.text else {}


def _account_email(account):
    """Look up the account's email via the Gmail profile (cached in the token file)."""
    label, data = _resolve(account)
    if data.get("email"):
        return data["email"]
    profile = _gmail_get("/profile", account)
    data["email"] = profile.get("emailAddress", "")
    _save_tokens(data)
    return data["email"]


def _auth_url_for(label: str, state: str) -> str:
    port = _auth_port()
    from urllib.parse import urlencode
    return AUTH_URL + "?" + urlencode({
        "client_id": _client_id(),
        "redirect_uri": f"http://localhost:{port}{REDIRECT_PATH}",
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",     # -> issue a refresh token
        "prompt": "consent",          # always issue a refresh token
        "state": state,
    })


def _finish(code: str, label: str) -> str:
    """Complete an auth: exchange code, discover email, store tokens."""
    redirect_uri = f"http://localhost:{_auth_port()}{REDIRECT_PATH}"
    data = _exchange_code(code, redirect_uri)
    # access token from the exchange works for the profile lookup
    profile = requests.get(f"{GMAIL_API}/profile",
                           headers={"Authorization": f"Bearer {data['access_token']}"},
                           timeout=30).json()
    record = {
        "label": label,
        "email": profile.get("emailAddress", ""),
        "client_id": _client_id(),
        "refresh_token": data.get("refresh_token", ""),
        "access_token": data["access_token"],
        "expires_at": time.time() + int(data.get("expires_in", 3600)) - 60,
        "scopes": SCOPES,
    }
    if not record["refresh_token"]:
        return (f"ERROR: Google did not return a refresh token for '{label}'. "
                "Retry auth_url() — if it persists, remove the app at "
                "myaccount.google.com/permissions and try again.")
    _save_tokens(record)
    return f"account '{label}' connected as {record['email']}"


# ----------------------------------------------------------- callback webserver

_OK_HTML = b"""<html><body style="font-family:sans-serif;padding:2em">
<h2>Tron: Google account connected</h2>
<p>You can close this tab and go back to the chat.</p></body></html>"""
_ERR_HTML = b"""<html><body style="font-family:sans-serif;padding:2em">
<h2>Tron: Google auth failed</h2>
<pre id=x></pre>
<p>Copy everything after <b>code=</b> in the address bar of the page that
preceded this one and send it to Tron.</p>
<script>document.getElementById('x').textContent = %s</script>
</body></html>"""


class _CallbackHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        qs = parse_qs(urlparse(self.path).query)
        state = (qs.get("state") or [""])[0]
        code = (qs.get("code") or [""])[0]
        error = (qs.get("error") or [""])[0]
        with _lock:
            pending = _pending.pop(state, None)
        if error:
            self._respond(400, _ERR_HTML % json.dumps(error).encode())
            return
        if pending is None or not code:
            self._respond(400, _ERR_HTML % json.dumps("unknown or expired auth request").encode())
            return
        try:
            result = _finish(code, pending["label"])
            self._respond(200, _OK_HTML)
            print(f"[google] {result}")
        except Exception as e:
            self._respond(500, _ERR_HTML % json.dumps(str(e)).encode())

    def _respond(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # keep the harness log clean


def _ensure_server():
    global _server, _server_thread
    with _server_lock:
        if _server is not None:
            return
        try:
            _server = ThreadingHTTPServer(("127.0.0.1", _auth_port()), _CallbackHandler)
        except OSError as e:
            _server = None
            raise RuntimeError(
                f"could not listen on localhost:{_auth_port()} ({e}). "
                "Set GOOGLE_AUTH_PORT in pluginsecrets and add the matching "
                "redirect URI in Google Cloud Console."
            )
        _server_thread = threading.Thread(target=_server.serve_forever, daemon=True)
        _server_thread.start()
        print(f"[google] auth callback server on http://localhost:{_auth_port()}{REDIRECT_PATH}")


def _server_watchdog():
    """Stop the callback server when there have been no pending auths for a while."""
    while True:
        time.sleep(15)
        global _server
        with _lock:
            now = time.time()
            stale = [s for s, p in _pending.items() if now - p["created"] > PENDING_TTL]
            for s in stale:
                _pending.pop(s, None)
            has_pending = bool(_pending)
        if not has_pending and _server is not None and not _pending:
            with _server_lock:
                if _server is not None:
                    try:
                        _server.shutdown()
                        _server.server_close()
                    except Exception:
                        pass
                    _server = None
                    print("[google] auth callback server stopped (idle)")


# ----------------------------------------------------------------- model-facing

def harnessStartup(api):
    if not _client_id() or not _client_secret():
        print("[google] GOOGLE_CLIENT_ID/GOOGLE_CLIENT_SECRET not set in pluginsecrets; plugin inactive")
        return
    threading.Thread(target=_server_watchdog, daemon=True).start()
    accts = _accounts()
    print(f"[google] ready with {len(accts)} account(s): {[l for l, _ in accts]}")


def auth_url(label: str) -> str:
    """Model-facing: start OAuth for an account and return the consent link.

    Send this link to the user. If they approve on the Tron machine, the
    account connects automatically. Otherwise they copy the ?code=... value
    from their browser's address bar and you call finish_auth(code, label).
    Re-calling with an existing label re-authenticates that account.
    """
    if not _client_id():
        return "ERROR: GOOGLE_CLIENT_ID/GOOGLE_CLIENT_SECRET not set in pluginsecrets"
    label = label.strip().lower()
    state = base64.urlsafe_b64encode(os.urandom(9)).decode()
    try:
        _ensure_server()
    except RuntimeError as e:
        return f"ERROR: {e}"
    with _lock:
        _pending[state] = {"label": label, "created": time.time()}
    return _auth_url_for(label, state)


def finish_auth(code: str, label: str) -> str:
    """Model-facing: complete auth manually with the ?code=... from the browser.

    Use when the user approved on another device and the localhost redirect
    could not reach Tron. `code` is the value after "code=" in their URL
    (stop at the next "&"). `label` is the account label from auth_url().
    """
    label = label.strip().lower()
    code = code.strip()
    # tolerate the user pasting the whole url or including the trailing &...
    if "://" in code:
        qs = parse_qs(urlparse(code).query)
        code = (qs.get("code") or [""])[0]
    code = code.split("&")[0]
    try:
        return _finish(code, label)
    except Exception:
        return "ERROR: " + traceback.format_exc()


def accounts() -> str:
    """Model-facing: list connected Google accounts and their emails/status."""
    try:
        out = []
        for label, data in _accounts():
            out.append({
                "label": label,
                "email": data.get("email", "?"),
                "has_refresh_token": bool(data.get("refresh_token")),
            })
        return json.dumps(out)
    except Exception:
        return "ERROR: " + traceback.format_exc()


# ------------------------------------------------------------------------ gmail

def _decode_header_value(value: str) -> str:
    try:
        return _decode_header_parts(value)
    except Exception:
        return value or ""


def _decode_header_parts(value: str):
    parts = decode_header(value or "")
    out = []
    for text, enc in parts:
        if isinstance(text, bytes):
            out.append(text.decode(enc or "utf-8", "replace"))
        else:
            out.append(text)
    return "".join(out)


def _header(msg: dict, name: str) -> str:
    for h in msg.get("payload", {}).get("headers", []) or []:
        if h.get("name", "").lower() == name.lower():
            return _decode_header_value(h.get("value", ""))
    return ""


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _extract_body(payload: dict) -> str:
    """Find the best text body in a (possibly multipart) Gmail payload."""
    plain, html = [], []

    def walk(part):
        mime = part.get("mimeType", "")
        body = part.get("body", {})
        data = body.get("data")
        if data:
            text = _b64url_decode(data).decode("utf-8", "replace")
            if mime == "text/plain":
                plain.append(text)
            elif mime == "text/html":
                html.append(text)
        for sub in part.get("parts", []) or []:
            walk(sub)

    walk(payload)
    if plain:
        return "\n".join(plain)
    if html:  # crude html -> text
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", "\n".join(html),
                      flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", "", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()
    return ""


def _summarize(msg: dict) -> dict:
    return {
        "id": msg.get("id"),
        "threadId": msg.get("threadId"),
        "from": _header(msg, "From"),
        "to": _header(msg, "To"),
        "subject": _header(msg, "Subject"),
        "date": _header(msg, "Date"),
        "snippet": msg.get("snippet", ""),
        "unread": "UNREAD" in (msg.get("labelIds") or []),
    }


def unread_emails(max_results: int = 10, query: str = "is:unread", account=None) -> str:
    """Model-facing: list unread (or query-matched) emails as JSON summaries.

    query is a Gmail search string, e.g. 'is:unread', 'is:unread from:boss',
    'newer_than:2d has:attachment'. max_results caps how many are fetched.
    """
    try:
        listing = _gmail_get("/messages", account,
                             params={"q": query, "maxResults": int(max_results)})
        ids = [m["id"] for m in listing.get("messages", [])]
        out = []
        for mid in ids:
            msg = _gmail_get(f"/messages/{mid}", account, params={"format": "metadata",
                         "metadataHeaders": ["From", "To", "Subject", "Date"]})
            out.append(_summarize(msg))
        return json.dumps(out, indent=1)
    except Exception:
        return "ERROR: " + traceback.format_exc()


def read_email(msg_id: str, account=None) -> str:
    """Model-facing: fetch one email's full content as JSON (headers + text body)."""
    try:
        msg = _gmail_get(f"/messages/{msg_id}", account, params={"format": "full"})
        summary = _summarize(msg)
        summary["text"] = _extract_body(msg.get("payload", {}))
        return json.dumps(summary, indent=1)
    except Exception:
        return "ERROR: " + traceback.format_exc()


def _modify_labels(msg_ids, add=None, remove=None, account=None) -> str:
    body = {}
    if add:
        body["addLabelIds"] = add if isinstance(add, list) else [add]
    if remove:
        body["removeLabelIds"] = remove if isinstance(remove, list) else [remove]
    ids = msg_ids if isinstance(msg_ids, list) else [msg_ids]
    try:
        for mid in ids:
            _gmail_post(f"/messages/{mid}/modify", account, body)
        return f"ok ({len(ids)} message(s))"
    except Exception:
        return "ERROR: " + traceback.format_exc()


def mark_read(msg_id, account=None) -> str:
    """Model-facing: mark one or more emails as read. msg_id: str or list of ids."""
    return _modify_labels(msg_id, remove=["UNREAD"], account=account)


def mark_unread(msg_id, account=None) -> str:
    """Model-facing: mark one or more emails as unread."""
    return _modify_labels(msg_id, add=["UNREAD"], account=account)


def trash(msg_id, account=None) -> str:
    """Model-facing: move one or more emails to the trash (recoverable)."""
    return _modify_labels(msg_id, add=["TRASH"], account=account)


def delete_emails(msg_id, account=None) -> str:
    """Model-facing: permanently delete one or more emails (no undo)."""
    ids = msg_id if isinstance(msg_id, list) else [msg_id]
    try:
        for mid in ids:
            _gmail_post(f"/messages/{mid}/delete", account)
        return f"deleted {len(ids)} message(s)"
    except Exception:
        return "ERROR: " + traceback.format_exc()


def send_email(to: str, subject: str, body: str, cc: str = None, account=None) -> str:
    """Model-facing: send a new email. `to`/`cc` are comma-separated addresses."""
    try:
        raw = _build_raw("me", to, subject, body, cc=cc)
        _gmail_post("/messages/send", account, {"raw": raw})
        return f"sent to {to}"
    except Exception:
        return "ERROR: " + traceback.format_exc()


def reply(msg_id: str, body: str, cc: str = None, account=None) -> str:
    """Model-facing: reply to an email (threads via In-Reply-To/References)."""
    try:
        msg = _gmail_get(f"/messages/{msg_id}", account,
                         params={"format": "metadata",
                                 "metadataHeaders": ["From", "To", "Subject", "Message-ID"]})
        headers = {}
        for h in msg.get("payload", {}).get("headers", []) or []:
            headers.setdefault(h.get("name", "").lower(), _decode_header_value(h.get("value", "")))
        sender = headers.get("from", "")
        to_addr = _email_of(sender) or headers.get("to", "")
        if not to_addr:
            return f"ERROR: could not determine recipient of {msg_id}"
        subject = headers.get("subject", "")
        if not subject.lower().startswith("re:"):
            subject = "Re: " + subject
        message_id = headers.get("message-id", "")
        raw = _build_raw("me", to_addr, subject, body, cc=cc,
                         in_reply_to=message_id, references=message_id)
        _gmail_post("/messages/send", account, {"raw": raw})
        return f"replied to {to_addr} ({subject})"
    except Exception:
        return "ERROR: " + traceback.format_exc()


def _email_of(header_value: str) -> str:
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", header_value or "")
    return m.group(0) if m else ""


def _build_raw(sender, to, subject, body, cc=None, in_reply_to=None, references=None) -> str:
    """RFC 2822 message, base64url-encoded for the Gmail send endpoint."""
    lines = [f"To: {to}"]
    if cc:
        lines.append(f"Cc: {cc}")
    lines.append(f"Subject: {subject}")
    if in_reply_to:
        lines.append(f"In-Reply-To: <{in_reply_to.strip().strip('<>')}>")
        lines.append(f"References: <{(references or in_reply_to).strip('<>')}>")
    lines.append("MIME-Version: 1.0")
    lines.append("Content-Type: text/plain; charset=UTF-8")
    lines.append("")
    lines.append(body)
    msg = "\r\n".join(lines).encode("utf-8")
    return base64.urlsafe_b64encode(msg).decode()


# --------------------------------------------------------------------- calendar

def _fmt_event(ev: dict) -> dict:
    start = ev.get("start", {})
    end = ev.get("end", {})
    return {
        "id": ev.get("id"),
        "summary": ev.get("summary", "(no title)"),
        "start": start.get("dateTime") or start.get("date"),
        "end": end.get("dateTime") or end.get("date"),
        "location": ev.get("location", ""),
        "attendees": [a.get("email") for a in ev.get("attendees", []) or []],
        "html_link": ev.get("htmlLink", ""),
    }


def upcoming_events(max_results: int = 10, calendar_id: str = "primary", account=None) -> str:
    """Model-facing: list upcoming calendar events as JSON.

    calendar_id: 'primary' or a calendar id from calendar_list().
    """
    try:
        now = datetime.now(timezone.utc).isoformat()
        out = _cal_request("GET", f"/calendars/{calendar_id}/events", account, params={
            "maxResults": int(max_results),
            "orderBy": "startTime",
            "singleEvents": "true",
            "timeMin": now,
        })
        events = [_fmt_event(e) for e in out.get("items", [])]
        return json.dumps(events, indent=1)
    except Exception:
        return "ERROR: " + traceback.format_exc()


def events_between(start: str, end: str, calendar_id: str = "primary", account=None) -> str:
    """Model-facing: list events in a window. start/end are ISO strings,
    e.g. '2026-12-12T09:00:00' or dates like '2026-12-12'."""
    try:
        out = _cal_request("GET", f"/calendars/{calendar_id}/events", account, params={
            "orderBy": "startTime",
            "singleEvents": "true",
            "timeMin": _as_rfc3339(start),
            "timeMax": _as_rfc3339(end),
        })
        return json.dumps([_fmt_event(e) for e in out.get("items", [])], indent=1)
    except Exception:
        return "ERROR: " + traceback.format_exc()


def _as_rfc3339(value: str) -> str:
    value = value.strip().replace(" ", "T")
    if "T" not in value:
        value += "T00:00:00"
    if not re.search(r"(Z|[+-]\d{2}:?\d{2})$", value):
        value = value.replace(" ", "T")
        # naive -> assume local time, attach offset
        value = datetime.fromisoformat(value).astimezone().isoformat()
    return value


def calendar_list(account=None) -> str:
    """Model-facing: list the account's calendars as JSON (id + name)."""
    try:
        out = _cal_request("GET", "/users/me/calendarList", account)
        return json.dumps(
            [{"id": c.get("id"), "summary": c.get("summary"),
              "primary": c.get("primary", False)} for c in out.get("items", [])],
            indent=1,
        )
    except Exception:
        return "ERROR: " + traceback.format_exc()


def create_event(summary: str, start: str, end: str, calendar_id: str = "primary",
                 description: str = None, location: str = None,
                 attendees: list = None, account=None) -> str:
    """Model-facing: create a calendar event. Returns JSON {id, link}.

    start/end: 'YYYY-MM-DD HH:MM' / ISO datetime (naive = calendar timezone),
    or a bare 'YYYY-MM-DD' for an all-day event. attendees: list of emails.
    """
    try:
        body = {"summary": summary}
        body["start"] = _event_time(start)
        body["end"] = _event_time(end)
        if description:
            body["description"] = description
        if location:
            body["location"] = location
        if attendees:
            body["attendees"] = [{"email": a} for a in attendees]
        ev = _cal_request("POST", f"/calendars/{calendar_id}/events", account, body=body)
        return json.dumps({"id": ev.get("id"), "link": ev.get("htmlLink", ""),
                           "summary": ev.get("summary", summary)})
    except Exception:
        return "ERROR: " + traceback.format_exc()


def _event_time(value: str) -> dict:
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return {"date": value}
    if " " in value and "T" not in value:
        value = value.replace(" ", "T")
    return {"dateTime": _as_rfc3339(value)}


def delete_event(event_id: str, calendar_id: str = "primary", account=None) -> str:
    """Model-facing: delete a calendar event by id."""
    try:
        _cal_request("DELETE", f"/calendars/{calendar_id}/events/{event_id}", account)
        return f"deleted event {event_id}"
    except Exception:
        return "ERROR: " + traceback.format_exc()
