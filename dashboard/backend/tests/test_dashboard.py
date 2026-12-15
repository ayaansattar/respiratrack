from pathlib import Path
from time import sleep

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import main
from app.config import Settings
from app.inference import HOP, Model, ProtocolError, SR

ROOT = Path(__file__).resolve().parents[3]
ORIGIN = "http://127.0.0.1:8000"
WS = "ws://127.0.0.1:8000/ws"
SILENCE = np.zeros(HOP, dtype="<f4").tobytes()
ZERO = {"cough": 0, "throat_clear": 0, "episodes": 0}


@pytest.fixture(scope="module")
def model():
    return Model()


@pytest.fixture(scope="module")
def audio():
    samples, rate = sf.read(ROOT / "samples" / "synthetic_cough_clusters.wav", dtype="float32")
    assert rate == SR and samples.ndim == 1
    return samples


@pytest.fixture
def client(model, monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda: (model, ProtocolError))
    with TestClient(main.create_app(), base_url=ORIGIN) as client:
        yield client


def frames(audio):
    for start in range(0, len(audio), HOP):
        yield audio[start:start + HOP].astype("<f4").tobytes()


def start(socket, mode="live"):
    ready = socket.receive_json()
    assert ready == {"type": "ready", "protocol": 1, "sample_rate": SR, "chunk_samples": HOP,
                     "encoding": "f32le", "episode_gap_s": 2.0}
    socket.send_json({"type": "start", "mode": mode})
    result = socket.receive_json()
    assert result["type"] == "started"
    return result["session_id"]


def test_chunk_time_level_and_initializing(model):
    session = model.session("live")
    update = session.push(np.full(HOP, 0.1, dtype="<f4").tobytes())
    assert update["time_s"] == 0.1
    assert update["level_db"] == pytest.approx(-20)
    assert update["counts"] == ZERO
    assert update["probs"] is None
    for _ in range(9):
        update = session.push(SILENCE)
    assert set(update["probs"]) == {"speech", "background", "cough", "throat_clear"}
    assert sum(update["probs"].values()) == pytest.approx(1)


@pytest.mark.parametrize("bad", [
    b"", b"x", bytes(6404), bytes(6396), np.full(HOP, np.nan, dtype="<f4").tobytes(),
    np.full(HOP, np.inf, dtype="<f4").tobytes(), np.full(HOP, 1.01, dtype="<f4").tobytes(),
])
def test_invalid_audio(model, bad):
    session = model.session("live")
    with pytest.raises(ProtocolError):
        session.push(bad)
    assert session.samples == 0


def test_real_model_replay_isolated_and_bounded(model, audio):
    one = model.session("replay")
    two = model.session("live")
    assert one.detector.M is two.detector.M
    events = []
    for frame in frames(audio):
        events.extend(one.push(frame)["new_events"])
        assert len(one.detector.events) <= 1
        assert len(one.detector.audio) <= 8 * SR
        assert len(one.detector.win_t) <= 81
    result = one.finish()
    assert result["counts"] == {"cough": 5, "throat_clear": 1, "episodes": 1}
    assert result["time_s"] == 60
    assert result["padding_s"] == 1.7
    assert len(events + result["new_events"]) == 6
    assert [event["time_s"] for event in events if event.get("episode_started")] == [47.34]
    assert two.push(SILENCE)["counts"] == ZERO
    assert two.samples == HOP

    one.reset()
    assert one.detector.events == one.detector.win_t == []
    first = one.push(SILENCE)
    assert first["time_s"] == 0.1 and first["probs"] is None and first["counts"] == ZERO
    assert two.push(SILENCE)["time_s"] == 0.2


def test_websocket_replay_finalizes_a_pending_real_event(client, audio):
    with client.websocket_connect(WS, headers={"origin": ORIGIN}) as socket:
        session_id = start(socket, "replay")
        cutoff = 23.73
        for sequence, frame in enumerate(frames(audio[:int(cutoff * SR)]), 1):
            socket.send_bytes(frame)
            result = socket.receive_json()
            assert result["type"] == "update"
            assert result["sequence"] == sequence
            assert result["session_id"] == session_id
            assert result["new_events"] == []
        assert result["time_s"] == cutoff
        socket.send_json({"type": "finish"})
        completed = socket.receive_json()
        assert completed["type"] == "completed"
        assert completed["time_s"] == cutoff
        assert completed["padding_s"] == 1.77
        assert completed["new_events"][0]["time_s"] == 23.3
        assert completed["counts"] == {"cough": 0, "throat_clear": 1, "episodes": 0}
        with pytest.raises(WebSocketDisconnect) as error:
            socket.receive_json()
        assert error.value.code == 1000


def test_stop_reset_and_reconnect(client):
    with client.websocket_connect(WS) as socket:
        original = start(socket)
        socket.send_bytes(SILENCE)
        assert socket.receive_json()["time_s"] == 0.1
        socket.send_json({"type": "reset"})
        reset = socket.receive_json()
        assert reset["type"] == "reset" and reset["session_id"] != original
        socket.send_bytes(SILENCE)
        new = socket.receive_json()
        assert new["session_id"] == reset["session_id"]
        assert new["time_s"] == 0.1 and new["sequence"] == 1
        socket.send_json({"type": "stop"})
        assert socket.receive_json() == {"type": "stopped", "session_id": reset["session_id"]}
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    assert client.app.state.sessions == 0
    with client.websocket_connect(WS) as socket:
        assert start(socket) not in (original, reset["session_id"])


def test_paused_replay_keeps_session_and_ignores_active_idle_timeout(client, monkeypatch):
    monkeypatch.setattr(main, "IDLE_TIMEOUT", 0.25)
    with client.websocket_connect(WS) as socket:
        session_id = start(socket, "replay")
        socket.send_bytes(SILENCE)
        assert socket.receive_json()["time_s"] == 0.1
        socket.send_json({"type": "pause"})
        assert socket.receive_json() == {"type": "paused", "session_id": session_id}
        socket.send_bytes(SILENCE)
        assert socket.receive_json()["time_s"] == 0.2
        sleep(0.35)
        socket.send_json({"type": "resume"})
        assert socket.receive_json() == {"type": "resumed", "session_id": session_id}
        socket.send_bytes(SILENCE)
        update = socket.receive_json()
        assert (update["session_id"], update["sequence"], update["time_s"]) == (session_id, 3, 0.3)
    assert client.app.state.sessions == 0


@pytest.mark.parametrize("payload, before_start", [
    ({"type": "start", "mode": "live"}, False),
    ({"type": "finish"}, False),
    ({"type": "pause"}, False),
    ({"type": "resume"}, False),
    ({"type": "start", "mode": "other"}, True),
    ({"type": "start", "mode": "live", "extra": True}, True),
    ("bad JSON", True),
    (SILENCE, True),
    (b"invalid data", False),
])
def test_protocol_errors(client, payload, before_start):
    with client.websocket_connect(WS) as socket:
        if before_start:
            assert socket.receive_json()["type"] == "ready"
        else:
            start(socket)
        if isinstance(payload, dict):
            socket.send_json(payload)
        elif isinstance(payload, bytes):
            socket.send_bytes(payload)
        else:
            socket.send_text(payload)
        assert socket.receive_json()["code"] == "protocol"
        with pytest.raises(WebSocketDisconnect) as error:
            socket.receive_json()
        assert error.value.code == 1008


def test_short_replay_chunk_must_be_last(model):
    session = model.session("replay")
    assert session.push(SILENCE[:400])["time_s"] == 100 / SR
    with pytest.raises(ProtocolError, match="short replay frame"):
        session.push(SILENCE)


def test_two_slots_and_disconnect_cleanup(client):
    with client.websocket_connect(WS) as one, client.websocket_connect(WS) as two:
        assert start(one) != start(two)
        with client.websocket_connect(WS) as three:
            assert three.receive_json()["code"] == "busy"
        one.send_bytes(SILENCE)
        two.send_bytes(SILENCE)
        assert one.receive_json()["time_s"] == two.receive_json()["time_s"] == 0.1
    assert client.app.state.sessions == 0
    with client.websocket_connect(WS) as subsequent:
        start(subsequent)


def test_idle_session_is_released(client, monkeypatch):
    monkeypatch.setattr(main, "IDLE_TIMEOUT", 0.1)
    with client.websocket_connect(WS) as socket:
        assert socket.receive_json()["type"] == "ready"
        assert socket.receive_json()["code"] == "timeout"
    assert client.app.state.sessions == 0


def test_sample_allowlist_and_origin_checks(client):
    assert client.get("/api/health").json() == {"model_ready": True}
    for name in ("clusters", "mixed", "noisy"):
        response = client.get(f"/api/samples/{name}", headers={"Range": "bytes=0-11"})
        assert response.status_code == 206
        assert response.headers["content-type"] == "audio/wav"
        assert response.content.startswith(b"RIFF")
    for path in ("%2E%2E%2Fhealth", "%2E%2E%2F%2E%2E%2Fout%2Fclip_model.joblib",
                 "synthetic_cough_clusters.wav", "clusters_labels.txt"):
        assert client.get(f"/api/samples/{path}").status_code == 404
    assert client.get("/api/health", headers={"host": "foreign.example"}).status_code == 400
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(WS, headers={"origin": "http://foreign.example"}):
            pass


def test_unavailable_model_keeps_api_up(monkeypatch):
    def fail():
        raise ImportError("test dependency unavailable")

    monkeypatch.setattr(main, "load_model", fail)
    with TestClient(main.create_app(), base_url=ORIGIN) as client:
        assert client.get("/api/health").status_code == 503
        assert client.get("/api/health").json() == {"model_ready": False}
        assert client.get("/health").status_code == 503
        with client.websocket_connect(WS) as socket:
            assert socket.receive_json()["code"] == "model_unavailable"


def test_inference_failure_releases_session(client, monkeypatch):
    class FailingSession:
        def push(self, _):
            raise RuntimeError("test inference error")

    monkeypatch.setattr(client.app.state.model, "session", lambda _: FailingSession())
    with client.websocket_connect(WS) as socket:
        start(socket)
        socket.send_bytes(SILENCE)
        assert socket.receive_json()["code"] == "inference_failed"
    assert client.app.state.sessions == 0


PUBLIC = "https://respiratrack-example.onrender.com"
PUBLIC_WS = "ws://respiratrack-example.onrender.com/ws"


def test_static_routes_and_readiness(client, tmp_path):
    (tmp_path / "index.html").write_text("<html>dashboard</html>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc.js").write_text("export {}")
    (tmp_path / "capture-worklet.js").write_text("export {}")
    site = main.create_app(dist=tmp_path, samples=tmp_path / "samples")
    with TestClient(site, base_url=ORIGIN) as http:
        assert http.get("/health").json() == {"model_ready": True, "frontend_ready": True}
        for route in ("/", "/replay", "/session/detail"):
            response = http.get(route, headers={"accept": "text/html"})
            assert response.text == "<html>dashboard</html>"
            assert response.headers["cache-control"] == "no-cache"
            assert "microphone=(self)" in response.headers["permissions-policy"]
        assert http.head("/replay", headers={"accept": "text/html"}).status_code == 200
        asset = http.get("/assets/index-abc.js")
        assert "javascript" in asset.headers["content-type"]
        assert "immutable" in asset.headers["cache-control"]
        assert http.get("/capture-worklet.js").headers["cache-control"] == "no-cache"
        for route in ("/api/unknown", "/ws", "/assets/missing", "/missing.js"):
            assert http.get(route, headers={"accept": "text/html"}).status_code == 404
        assert http.get("/replay", headers={"accept": "application/json"}).status_code == 404
        assert http.get("/api/samples").json() == {"samples": []}
        assert http.get("/api/samples/clusters").status_code == 404

    empty = main.create_app(dist=tmp_path / "missing-build")
    with TestClient(empty, base_url=ORIGIN) as http:
        assert http.get("/health").status_code == 503
        assert http.get("/api/health").status_code == 200
    assert client.get("/api/samples").json() == {"samples": ["clusters", "mixed", "noisy"]}


def test_render_origin_and_forwarded_headers(client, monkeypatch):
    monkeypatch.setenv("RENDER_EXTERNAL_URL", PUBLIC)
    monkeypatch.setenv("RESPIRATRACK_PUBLIC_URL", "https://example.edu/")
    settings = Settings.from_env()
    assert settings.allowed_hosts == ["127.0.0.1", "localhost", "respiratrack-example.onrender.com", "example.edu"]
    with TestClient(main.create_app(settings), base_url=PUBLIC) as http:
        assert http.get("/api/health").status_code == 200
        assert http.get("/api/health", headers={"host": "unknown.example"}).status_code == 400
        # The network hop from the TLS proxy arrives as ws://.
        with http.websocket_connect(PUBLIC_WS, headers={"origin": PUBLIC}) as socket:
            start(socket)
            socket.send_bytes(SILENCE)
            assert socket.receive_json()["time_s"] == 0.1
        for headers in ({}, {"origin": "http://respiratrack-example.onrender.com"},
                        {"origin": "https://unknown.example", "x-forwarded-host": "unknown.example",
                         "x-forwarded-proto": "https"}, {"origin": "https://example.edu"}):
            with pytest.raises(WebSocketDisconnect), http.websocket_connect(PUBLIC_WS, headers=headers):
                pass


@pytest.mark.parametrize("public_domain", [None, "respiratrack-test.up.railway.app"])
def test_railway_health_probe_is_ready_without_origin(client, monkeypatch, tmp_path, public_domain):
    monkeypatch.setenv("RAILWAY_SERVICE_ID", "test-service")
    if public_domain:
        monkeypatch.setenv("RAILWAY_PUBLIC_DOMAIN", public_domain)
    else:
        monkeypatch.delenv("RAILWAY_PUBLIC_DOMAIN", raising=False)
    (tmp_path / "index.html").write_text("<html>dashboard</html>")
    probe_url = "http://healthcheck.railway.app:13711"
    with TestClient(main.create_app(dist=tmp_path), base_url=probe_url) as http:
        response = http.get("/health")
        assert response.status_code == 200
        assert response.json() == {"model_ready": True, "frontend_ready": True}
        for path in ("/", "/api/health", "/api/samples"):
            assert http.get(path).status_code == 400
        with pytest.raises(WebSocketDisconnect), http.websocket_connect("ws://healthcheck.railway.app:13711/ws"):
            pass
    with TestClient(main.create_app(dist=tmp_path / "missing-build"), base_url=probe_url) as http:
        assert http.get("/health").status_code == 503


def test_railway_accepts_only_same_public_origin_through_proxy(client, monkeypatch):
    host = "respiratrack-test.up.railway.app"
    origin = f"https://{host}"
    ws = f"ws://{host}/ws"
    monkeypatch.setenv("RAILWAY_PUBLIC_DOMAIN", host)
    with TestClient(main.create_app(), base_url=f"http://{host}") as http:
        assert http.get("/api/health").status_code == 200
        with http.websocket_connect(ws, headers={"origin": origin}) as socket:
            start(socket)
            socket.send_bytes(SILENCE)
            assert socket.receive_json()["time_s"] == 0.1
        denied = ({}, {"origin": f"http://{host}"},
                  {"origin": "https://other.up.railway.app", "x-forwarded-host": "other.up.railway.app",
                   "x-forwarded-proto": "https"})
        for headers in denied:
            with pytest.raises(WebSocketDisconnect), http.websocket_connect(ws, headers=headers):
                pass
        assert http.get("/health", headers={"host": "other.up.railway.app"}).status_code == 400


def test_railway_health_hostname_is_not_trusted_on_localhost(client):
    assert client.get("/health", headers={"host": "healthcheck.railway.app"}).status_code == 400


def test_paused_public_session_expires(client, monkeypatch):
    monkeypatch.setattr(main, "PUBLIC_SESSION_TIMEOUT", 0.25)
    with TestClient(main.create_app(Settings((PUBLIC,))), base_url=PUBLIC) as http:
        with http.websocket_connect(PUBLIC_WS, headers={"origin": PUBLIC}) as socket:
            start(socket, "replay")
            socket.send_json({"type": "pause"})
            assert socket.receive_json()["type"] == "paused"
            assert socket.receive_json()["code"] == "session_limit"
        assert http.app.state.sessions == 0


def test_server_caps_audio_replay(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_REPLAY_SECONDS", 0.1)
    with client.websocket_connect(WS) as socket:
        start(socket, "replay")
        socket.send_bytes(SILENCE)
        assert socket.receive_json()["time_s"] == 0.1
        socket.send_bytes(SILENCE)
        assert socket.receive_json()["code"] == "session_limit"
