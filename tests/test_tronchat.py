"""Exercise the real HTTP boundary without contacting the model or Firebase."""
import base64
import importlib.util
import io
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from PIL import Image


@pytest.fixture
def chat(tmp_path):
    path = Path(__file__).resolve().parents[1] / "plugins" / "tronchat.py"
    spec = importlib.util.spec_from_file_location("test_tronchat", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._ROOT = tmp_path
    mod._initialize()
    incoming = []
    mod._api = SimpleNamespace(insert_plugin_msg=lambda *args: incoming.append(args))
    httpd = mod._Server(("127.0.0.1", 0), mod._Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    mod.url = f"http://127.0.0.1:{httpd.server_port}"
    mod.headers = {"Authorization": "Bearer " + mod._password}
    mod.incoming = incoming
    mod.httpd = httpd
    yield mod
    httpd.shutdown()
    httpd.server_close()


def post(chat, **body):
    return requests.post(chat.url + "/v1/messages", headers=chat.headers,
                         json={"client_id": str(uuid.uuid4()), **body}, timeout=5)


def test_authentication_precedes_storage_and_media(chat):
    for path in ["/v1/status", "/v1/messages", "/v1/media/" + "a" * 32 + ".jpg"]:
        assert requests.get(chat.url + path, timeout=5).status_code == 401
    assert requests.post(chat.url + "/v1/messages", json={"text": "bad"}, timeout=5).status_code == 401
    assert not chat.incoming
    with chat._db() as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 0


def test_text_retry_and_model_reply_survive_reinitialization(chat):
    key = str(uuid.uuid4())
    first = post(chat, text="hello", client_id=key)
    retry = post(chat, text="hello", client_id=key)
    assert first.status_code == retry.status_code == 200
    assert first.json()["id"] == retry.json()["id"]
    assert chat.incoming == [("tronchat", "hello")]
    assert chat.say("hello back") == "sent"
    password = chat._password
    chat._initialize()
    assert chat._password == password
    response = requests.get(chat.url + "/v1/messages?after=1", headers=chat.headers, timeout=5).json()
    assert [(m["role"], m["text"]) for m in response["messages"]] == [("assistant", "hello back")]


def test_images_both_directions_and_path_confinement(chat):
    data = io.BytesIO()
    Image.new("RGB", (20, 30), "blue").save(data, "PNG")
    response = post(chat, image=base64.b64encode(data.getvalue()).decode(), text="look")
    assert response.status_code == 200
    message = chat.incoming[0][1]
    assert message["text"] == "look" and Path(message["image"]).is_file()
    assert chat.send_photo(message["image"], "image back") == "sent"
    result = requests.get(chat.url + "/v1/messages?after=1", headers=chat.headers, timeout=5).json()["messages"][0]
    media = requests.get(chat.url + result["image"], headers=chat.headers, timeout=5)
    assert media.status_code == 200 and media.headers["Content-Type"] == "image/jpeg"
    assert Image.open(io.BytesIO(media.content)).size == (20, 30)
    for path in ["/v1/media/password.txt", "/v1/media/..%2fpassword.txt"]:
        assert requests.get(chat.url + path, headers=chat.headers, timeout=5).status_code == 404


@pytest.mark.parametrize("body", [{"text": ""}, {"text": 123}, {"text": "x"*32001},
                                  {"image": "bm90IGFuIGltYWdl"}, {"image": "not-base64!"},
                                  {"text": "hello", "client_id": "not-a-uuid"}])
def test_bad_input_does_not_reach_model(chat, body):
    assert post(chat, **body).status_code == 400
    assert not chat.incoming


def test_long_poll_wakes_for_reply(chat):
    timer = threading.Timer(.15, lambda: chat.say("asynchronous reply"))
    timer.start()
    start = time.monotonic()
    result = requests.get(chat.url + "/v1/messages?after=0&wait=5", headers=chat.headers, timeout=6)
    timer.join()
    assert time.monotonic() - start < 2
    assert result.json()["messages"][0]["text"] == "asynchronous reply"


def test_credential_bruteforce_is_rate_limited(chat):
    for _ in range(20):
        assert requests.get(chat.url + "/v1/status", timeout=5).status_code == 401
    assert requests.get(chat.url + "/v1/status", timeout=5).status_code == 429


def test_model_exposes_only_message_functions(chat):
    import context
    assert set(context.plugin_fns(chat)) == {"say", "send_photo"}


def test_image_camera_orientation_is_preserved(chat):
    data = io.BytesIO()
    image = Image.new("RGB", (20, 30), "red")
    exif = Image.Exif()
    exif[274] = 6  # Camera requests a 90-degree clockwise rotation.
    image.save(data, "JPEG", exif=exif)
    response = post(chat, image=base64.b64encode(data.getvalue()).decode())
    assert response.status_code == 200
    assert Image.open(chat.incoming[0][1]["image"]).size == (30, 20)


def test_firebase_credential_configuration(chat, monkeypatch):
    monkeypatch.delenv("TRONCHAT_FIREBASE_CREDENTIALS", raising=False)
    assert chat._firebase_credentials_path() is None
    private_file = chat._ROOT / "firebase-service-account.json"
    private_file.write_text("{}")
    assert chat._firebase_credentials_path() == str(private_file)
    monkeypatch.setenv("TRONCHAT_FIREBASE_CREDENTIALS", "/private/override.json")
    assert chat._firebase_credentials_path() == "/private/override.json"


@pytest.fixture
def tls_files(tmp_path):
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Tron TLS test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .sign(key, hashes.SHA256()))
    cert_path, key_path = tmp_path / "test-cert.pem", tmp_path / "test-key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    return cert_path, key_path


def test_tls_authentication_and_stalled_handshake_isolation(chat, tls_files):
    import socket
    chat.httpd.tls_context = chat._tls_context(tls_files)
    secure = chat.url.replace("http:", "https:")
    # One client opens TCP but never sends its TLS ClientHello.
    stalled = socket.create_connection(("127.0.0.1", chat.httpd.server_port))
    try:
        response = requests.get(secure + "/v1/status", headers=chat.headers, verify=str(tls_files[0]), timeout=2)
        assert response.status_code == 200 and response.json()["tls"] is True
        assert requests.get(secure + "/v1/messages", verify=str(tls_files[0]), timeout=2).status_code == 401
        payload = {"text": "encrypted hello", "client_id": str(uuid.uuid4())}
        assert requests.post(secure + "/v1/messages", json=payload, headers=chat.headers,
                             verify=str(tls_files[0]), timeout=2).status_code == 200
        assert chat.incoming == [("tronchat", "encrypted hello")]
    finally:
        stalled.close()


def test_incomplete_tls_configuration_refuses_http_fallback(chat, monkeypatch):
    monkeypatch.setenv("TRONCHAT_TLS_CERT", "/private/cert.pem")
    monkeypatch.delenv("TRONCHAT_TLS_KEY", raising=False)
    with pytest.raises(ValueError, match="refusing HTTP fallback"):
        chat._tls_paths()


def test_firebase_payload_displays_background_alert_without_chat_content(chat):
    payload = chat._firebase_message("test-device-token", 42)
    assert payload["token"] == "test-device-token"
    assert payload["notification"] == {"title": "Tron", "body": "New message from Tron"}
    assert payload["data"] == {"message_id": "42"}
    assert payload["android"]["notification"] == {"channel_id": "tron_messages", "tag": "tron_messages"}
    assert payload["android"]["priority"] == "high"


def test_device_unregister_is_authenticated_and_specific(chat):
    token = "a-device-token-long-enough-for-validation"
    other = "another-device-token-long-enough-for-validation"
    for value in (token, other):
        assert requests.post(chat.url + "/v1/devices", json={"token": value}, headers=chat.headers, timeout=5).status_code == 200
    assert requests.post(chat.url + "/v1/devices/unregister", json={"token": token}, timeout=5).status_code == 401
    assert requests.post(chat.url + "/v1/devices/unregister", json={"token": token}, headers=chat.headers, timeout=5).status_code == 200
    with chat._db() as db:
        assert [row[0] for row in db.execute("SELECT token FROM devices")] == [other]
