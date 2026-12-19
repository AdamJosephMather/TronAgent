"""Android companion transport. Shared private chat; see README for HTTPS setup."""

import base64
import hmac
import io
import json
import os
import queue
import secrets
import sqlite3
import ssl
import threading
import time
import uuid
from http import server as _http
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

_ROOT = Path(__file__).resolve().parents[1] / "state" / "tronchat"
_api = None
_password = None
_state = "idle"
_firebase_ready = False
_changed = threading.Condition()
_pushes = queue.Queue(maxsize=1000)
_rate_lock = threading.Lock()
_attempts = {}
_MAX_BODY = 12 * 1024 * 1024
_REQ_LOG = _ROOT / "requests.log"


def _log_request(method, path, status, ms, address, extra=""):
    """One line per request: no headers, no creds, no bodies, no query strings."""
    try:
        if _REQ_LOG.exists() and _REQ_LOG.stat().st_size > 400_000:
            _REQ_LOG.write_text("", encoding="utf-8")
        line = f"{time.strftime('%H:%M:%S')} {address} {method} {path} -> {status} {ms}ms {extra}\n"
        with open(_REQ_LOG, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass



def _db():
    db = sqlite3.connect(str(_ROOT / "chat.sqlite3"), timeout=15)
    db.row_factory = sqlite3.Row
    return db


def _initialize():
    global _password
    _ROOT.mkdir(parents=True, exist_ok=True)
    (_ROOT / "media").mkdir(exist_ok=True)
    password_file = _ROOT / "password.txt"
    if not password_file.exists():
        try:
            with password_file.open("x", encoding="utf-8") as f:
                f.write(secrets.token_urlsafe(32) + "\n")
            os.chmod(password_file, 0o600)
        except FileExistsError:
            pass
    _password = password_file.read_text(encoding="utf-8").strip()
    if len(_password) < 24:
        raise ValueError("TronChat password must contain at least 24 characters")
    with _db() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL,
                text TEXT NOT NULL, image TEXT, created REAL NOT NULL,
                client_id TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS devices (token TEXT PRIMARY KEY, updated REAL NOT NULL);
        """)


def _message(row):
    data = dict(row)
    if data["image"]:
        data["image"] = "/v1/media/" + data["image"]
    return data


def _store(role, text, image=None, client_id=None):
    with _db() as db:
        cursor = db.execute(
            "INSERT OR IGNORE INTO messages(role,text,image,created,client_id) VALUES(?,?,?,?,?)",
            (role, text, image, time.time(), client_id))
        inserted = cursor.rowcount == 1
        row = db.execute("SELECT * FROM messages WHERE id=?", (cursor.lastrowid,)).fetchone() if inserted else db.execute(
            "SELECT * FROM messages WHERE client_id=?", (client_id,)).fetchone()
    with _changed:
        _changed.notify_all()
    result = _message(row)
    if inserted and role == "assistant":
        try:
            _pushes.put_nowait(str(result["id"]))
        except queue.Full:
            print("[tronchat] push queue full; message remains in history")
    return result, inserted


def _save_image(data):
    from PIL import Image, ImageOps
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Image exceeds 8 MB")
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("Image exceeds 24 megapixels")
        image.seek(0)
        image = ImageOps.exif_transpose(image)
        image.thumbnail((2400, 2400))
        name = uuid.uuid4().hex + ".jpg"
        image.convert("RGB").save(_ROOT / "media" / name, "JPEG", quality=90)
    return name


class _Server(_http.ThreadingHTTPServer):
    daemon_threads = True
    tls_context = None

    def __init__(self, *args, **kwargs):
        self._connections = threading.BoundedSemaphore(64)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            # Handshake in a bounded worker, so a stalled TLS client cannot
            # block the listener from accepting other phones.
            context = self.tls_context
            if context is not None:
                request.settimeout(10)
                request = context.wrap_socket(request, server_side=True)
            super().process_request_thread(request, client_address)
        except (ssl.SSLError, OSError):
            self.shutdown_request(request)
        finally:
            self._connections.release()


def _tls_paths():
    cert = os.environ.get("TRONCHAT_TLS_CERT")
    key = os.environ.get("TRONCHAT_TLS_KEY")
    if not cert and not key:
        config = _ROOT / "tls.json"
        if not config.exists():
            return None
        data = json.loads(config.read_text(encoding="utf-8"))
        cert, key = data.get("cert_file"), data.get("key_file")
    if not cert or not key:
        raise ValueError("TLS requires both cert_file and key_file; refusing HTTP fallback")
    return Path(cert), Path(key)


def _tls_context(paths):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(str(paths[0]), str(paths[1]))
    return context


def _certificate_reload_loop(httpd, paths):
    signature = tuple(path.stat().st_mtime_ns for path in paths)
    while True:
        time.sleep(60)
        try:
            updated = tuple(path.stat().st_mtime_ns for path in paths)
            if updated != signature:
                # Keep the working context if renewal files are still being
                # written or do not match. New connections use the new context.
                context = _tls_context(paths)
                httpd.tls_context = context
                signature = updated
                print("[tronchat] renewed TLS certificate loaded")
        except (OSError, ssl.SSLError):
            print("[tronchat] TLS reload deferred; keeping current certificate")


class _Handler(_http.BaseHTTPRequestHandler):
    server_version = "TronChat/1"

    def log_message(self, *args):
        pass  # Never log credentials, message bodies, or URL query strings.

    def _note(self, status, extra=""):
        try:
            path = urlsplit(self.path).path
            ms = int((time.monotonic() - getattr(self, "_t0", time.monotonic())) * 1000)
            _log_request(self.command, path, status, ms, self.client_address[0], extra)
        except Exception:
            pass

    def handle_one_request(self):
        # A phone dropping mid-response is normal on a mobile link; never print a traceback.
        try:
            super().handle_one_request()
        except (OSError, ssl.SSLError) as error:
            self.close_connection = True
            try:
                self._note(0, f"dropped {type(error).__name__}")
            except Exception:
                pass

    def setup(self):
        super().setup()
        self._t0 = time.monotonic()
        self.connection.settimeout(35)

    def _json(self, status, value):
        data = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)
        self._note(status, f"{len(data)}B")

    def _authorized(self):
        address = self.client_address[0]
        now = time.monotonic()
        with _rate_lock:
            # Expire entries to bound memory even when probed by many addresses.
            for key in list(_attempts):
                if _attempts[key][0] < now - 60:
                    del _attempts[key]
            if _attempts.get(address, (0, 0))[1] >= 20:
                self._json(429, {"error": "Too many attempts; retry in one minute"})
                return False
        actual = self.headers.get("Authorization", "")
        if not hmac.compare_digest(actual.encode(), ("Bearer " + _password).encode()):
            with _rate_lock:
                start, count = _attempts.get(address, (now, 0))
                _attempts[address] = (start, count + 1)
            self._json(401, {"error": "Incorrect password"})
            return False
        return True

    def do_GET(self):
        if not self._authorized():
            return
        url = urlsplit(self.path)
        if url.path == "/v1/status":
            self._json(200, {"name": "Tron", "state": _state, "protocol": 1,
                             "firebase": _firebase_ready, "tls": self.server.tls_context is not None})
        elif url.path == "/v1/messages":
            try:
                query = parse_qs(url.query)
                after = max(0, int(query.get("after", ["0"])[0]))
                wait = min(25, max(0, int(query.get("wait", ["0"])[0])))
            except ValueError:
                self._json(400, {"error": "Invalid cursor"})
                return
            deadline = time.monotonic() + wait
            initial_state = _state
            while True:
                with _changed:
                    with _db() as db:
                        rows = db.execute("SELECT * FROM messages WHERE id>? ORDER BY id LIMIT 100", (after,)).fetchall()
                    if rows or _state != initial_state or time.monotonic() >= deadline:
                        break
                    _changed.wait(min(1, deadline - time.monotonic()))
            self._json(200, {"messages": [_message(row) for row in rows], "state": _state})
        elif url.path.startswith("/v1/media/"):
            name = url.path.removeprefix("/v1/media/")
            if len(name) != 36 or not name.endswith(".jpg") or any(c not in "0123456789abcdef" for c in name[:-4]):
                self._json(404, {"error": "Image not found"})
                return
            path = _ROOT / "media" / name
            if not path.is_file():
                self._json(404, {"error": "Image not found"})
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=86400")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (OSError, ssl.SSLError) as error:
                self._note(200, f"media aborted by client after {len(data)}B: {type(error).__name__}")
                return
            self._note(200, f"media {len(data)}B")
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._authorized():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= _MAX_BODY:
                self._json(413, {"error": "Request exceeds 12 MB or is empty"})
                return
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if self.path in ("/v1/devices", "/v1/devices/unregister"):
                token = body.get("token", "")
                if not isinstance(token, str) or not 20 < len(token) < 4096:
                    raise ValueError("Invalid Firebase token")
                with _db() as db:
                    if self.path.endswith("/unregister"):
                        db.execute("DELETE FROM devices WHERE token=?", (token,))
                    else:
                        db.execute("INSERT OR REPLACE INTO devices VALUES(?,?)", (token, time.time()))
                self._json(200, {"ok": True})
            elif self.path == "/v1/messages":
                text = body.get("text", "")
                client_id = str(uuid.UUID(body.get("client_id", "")))
                if not isinstance(text, str) or len(text) > 32000:
                    raise ValueError("Text must be at most 32000 characters")
                with _db() as db:
                    existing = db.execute("SELECT * FROM messages WHERE client_id=?", (client_id,)).fetchone()
                if existing:
                    self._json(200, _message(existing))
                    return
                image = None
                if body.get("image"):
                    image = _save_image(base64.b64decode(body["image"], validate=True))
                if not text.strip() and not image:
                    raise ValueError("Message is empty")
                message, inserted = _store("user", text, image, client_id)
                if inserted:
                    content = {"text": text or None, "image": str(_ROOT / "media" / image)} if image else text
                    _api.insert_plugin_msg("tronchat", content)
                self._json(200, message)
            else:
                self._json(404, {"error": "Not found"})
        except (ValueError, TypeError, OSError, KeyError) as error:
            self._json(400, {"error": str(error)[:200]})
        except Exception as error:
            print(f"[tronchat] request failed: {type(error).__name__}")
            self._json(500, {"error": "Server error; retry with the same message id"})


def _firebase_credentials_path():
    configured = os.environ.get("TRONCHAT_FIREBASE_CREDENTIALS")
    if configured:
        return configured
    default = _ROOT / "firebase-service-account.json"
    return str(default) if default.is_file() else None


def _push_loop():
    global _firebase_ready
    credentials_path = _firebase_credentials_path()
    credentials = None
    if credentials_path:
        try:
            from google.oauth2 import service_account
            credentials = service_account.Credentials.from_service_account_file(
                credentials_path, scopes=["https://www.googleapis.com/auth/firebase.messaging"])
            _firebase_ready = True
            print(f"[tronchat] Firebase configured for project {credentials.project_id}")
        except Exception as error:
            print(f"[tronchat] Firebase unavailable: {type(error).__name__}; history still works")
    while True:
        message_id = _pushes.get()
        if not credentials:
            continue
        try:
            from google.auth.transport.requests import Request
            import requests
            if not credentials.valid:
                credentials.refresh(Request())
            with _db() as db:
                tokens = [row[0] for row in db.execute("SELECT token FROM devices")]
            for token in tokens:
                response = requests.post(
                    f"https://fcm.googleapis.com/v1/projects/{credentials.project_id}/messages:send",
                    headers={"Authorization": "Bearer " + credentials.token},
                    json={"message": _firebase_message(token, message_id)},
                    timeout=15)
                error = response.json().get("error", {}) if not response.ok else {}
                if any(item.get("errorCode") == "UNREGISTERED" for item in error.get("details", [])):
                    with _db() as db:
                        db.execute("DELETE FROM devices WHERE token=?", (token,))
                elif not response.ok:
                    print(f"[tronchat] Firebase delivery failed: HTTP {response.status_code}")
        except Exception as error:
            print(f"[tronchat] Firebase delivery failed: {type(error).__name__}")


def _firebase_message(token, message_id):
    # Android displays this automatically in the background; in the foreground
    # the app callback fetches durable history. Payload stays small for images
    # and long text, and never contains passwords or private chat content.
    return {"token": token,
            "notification": {"title": "Tron", "body": "New message from Tron"},
            "data": {"message_id": str(message_id)},
            "android": {"priority": "high", "notification": {
                "channel_id": "tron_messages", "tag": "tron_messages"}}}


def _on_state_change(state):
    global _state
    _state = state
    with _changed:
        _changed.notify_all()


def harnessStartup(api):
    global _api
    _initialize()
    host = os.environ.get("TRONCHAT_HOST", "0.0.0.0")
    port = int(os.environ.get("TRONCHAT_PORT", "8766"))
    tls_paths = _tls_paths()
    tls_context = _tls_context(tls_paths) if tls_paths else None
    httpd = _Server((host, port), _Handler)
    httpd.tls_context = tls_context
    _api = api
    api.on_state_change(_on_state_change)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    threading.Thread(target=_push_loop, daemon=True).start()
    if tls_paths:
        threading.Thread(target=_certificate_reload_loop, args=(httpd, tls_paths), daemon=True).start()
    scheme = "https" if tls_context else "http"
    print(f"[tronchat] listening on {scheme}://{host}:{port}; password file: {_ROOT / 'password.txt'}")


def say(text: str) -> str:
    """Send text to the Tron Android app, persisting it for offline devices."""
    if not _api:
        return "ERROR: TronChat server is not running"
    if not isinstance(text, str) or not text.strip() or len(text) > 32000:
        return "ERROR: text must contain 1–32000 characters"
    _store("assistant", text)
    return "sent"


def send_photo(path: str, caption: str = None) -> str:
    """Send an image from disk to the Tron Android app, with an optional caption."""
    if not _api:
        return "ERROR: TronChat server is not running"
    try:
        if caption is not None and (not isinstance(caption, str) or len(caption) > 32000):
            return "ERROR: caption must be at most 32000 characters"
        with open(path, "rb") as f:
            image = _save_image(f.read(8 * 1024 * 1024 + 1))
        _store("assistant", caption or "", image)
        return "sent"
    except Exception as error:
        return f"ERROR: {error}"
