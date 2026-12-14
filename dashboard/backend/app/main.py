import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[3]
DIST = ROOT / "dashboard" / "frontend" / "dist"
SAMPLES = {
    "clusters": "synthetic_cough_clusters.wav",
    "mixed": "synthetic_mixed_speech.wav",
    "noisy": "synthetic_noisy.wav",
}
MAX_SESSIONS = 2
IDLE_TIMEOUT = 20
LOG = logging.getLogger("uvicorn.error")


def load_model():
    from .inference import Model, ProtocolError

    return Model(), ProtocolError


@asynccontextmanager
async def lifespan(app):
    app.state.sessions = 0
    app.state.pool = ThreadPoolExecutor(max_workers=MAX_SESSIONS, thread_name_prefix="detector")
    app.state.model = None
    try:
        app.state.model, app.state.protocol_error = await asyncio.get_running_loop().run_in_executor(
            app.state.pool, load_model
        )
    except Exception:
        LOG.exception("RespiraTrack could not load the model. Check dashboard dependencies and out/.")
    try:
        yield
    finally:
        app.state.pool.shutdown(cancel_futures=True)


def create_app():
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

    @app.get("/api/health")
    async def health():
        return {"model_ready": app.state.model is not None}

    @app.get("/api/samples/{sample_id}")
    async def sample(sample_id: str):
        name = SAMPLES.get(sample_id)
        if name is None or not (path := ROOT / "samples" / name).is_file():
            raise HTTPException(404, "Recording is unavailable.")
        return FileResponse(path, media_type="audio/wav")

    @app.get("/")
    async def index():
        if (DIST / "index.html").is_file():
            return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})
        return PlainTextResponse("Build the frontend with npm run build or use the Vite dev server.", 503)

    @app.websocket("/ws")
    async def stream(socket: WebSocket):
        origin = socket.headers.get("origin")
        expected = f"{'https' if socket.url.scheme == 'wss' else 'http'}://{socket.headers.get('host')}"
        if origin is not None and origin != expected:
            await socket.close(1008)
            return

        await socket.accept()
        if app.state.model is None:
            await send_error(socket, "model_unavailable", "Model unavailable. Check the server log and reinstall dashboard dependencies.", 1011)
            return
        if app.state.sessions >= MAX_SESSIONS:
            await send_error(socket, "busy", "All inference sessions are in use. Close another dashboard tab and retry.", 1013)
            return

        app.state.sessions += 1
        try:
            await serve(socket, app.state)
        except WebSocketDisconnect:
            pass
        except TimeoutError:
            await send_error(socket, "timeout", "Audio input timed out. Start a new session.", 1008)
        except app.state.protocol_error as error:
            await send_error(socket, "protocol", str(error), 1008)
        except Exception:
            LOG.exception("Dashboard inference session failed")
            await send_error(socket, "inference_failed", "Inference failed. Check the server log, then restart monitoring.", 1011)
        finally:
            app.state.sessions -= 1

    # Register after API and WebSocket handlers so only the built frontend is exposed.
    if DIST.is_dir():
        app.mount("/", StaticFiles(directory=DIST), name="frontend")
    return app


async def send_error(socket, code, message, close_code):
    try:
        await socket.send_json({"type": "error", "code": code, "message": message})
        await socket.close(close_code)
    except (WebSocketDisconnect, OSError):
        pass


async def serve(socket, state):
    from .inference import HOP, SR

    error = state.protocol_error
    session_id = uuid4().hex
    detector = None
    replay = False
    paused = False
    sequence = 0
    loop = asyncio.get_running_loop()
    await socket.send_json({
        "type": "ready", "protocol": 1, "sample_rate": SR, "chunk_samples": HOP,
        "encoding": "f32le", "episode_gap_s": state.model.episode_gap,
    })
    while True:
        frame = await asyncio.wait_for(socket.receive(), timeout=None if paused else IDLE_TIMEOUT)
        if frame["type"] == "websocket.disconnect":
            return
        if frame.get("bytes") is not None:
            if detector is None:
                raise error("Start a session before sending audio.")
            # A replay may deliver the last queued worklet frame after pause.
            update = await loop.run_in_executor(state.pool, detector.push, frame["bytes"])
            sequence += 1
            await socket.send_json({"type": "update", "session_id": session_id, "sequence": sequence, **update})
            continue

        raw = frame.get("text")
        if raw is None or len(raw) > 256:
            raise error("Send a JSON control message of at most 256 characters.")
        try:
            control = json.loads(raw)
        except (ValueError, RecursionError):
            raise error("Invalid JSON control message.") from None
        if not isinstance(control, dict):
            raise error("Control messages must be JSON objects.")

        if (control.get("type") == "start" and set(control) == {"type", "mode"}
                and control["mode"] in ("live", "replay") and detector is None):
            detector = state.model.session(control["mode"])
            replay = control["mode"] == "replay"
            await socket.send_json({"type": "started", "session_id": session_id})
        elif control == {"type": "pause"} and replay and not paused:
            paused = True
            await socket.send_json({"type": "paused", "session_id": session_id})
        elif control == {"type": "resume"} and paused:
            paused = False
            await socket.send_json({"type": "resumed", "session_id": session_id})
        elif control == {"type": "reset"} and detector is not None:
            detector.reset()
            paused = False
            session_id = uuid4().hex
            sequence = 0
            await socket.send_json({"type": "reset", "session_id": session_id})
        elif control == {"type": "finish"} and detector is not None:
            result = await loop.run_in_executor(state.pool, detector.finish)
            await socket.send_json({"type": "completed", "session_id": session_id, **result})
            await socket.close()
            return
        elif control == {"type": "stop"} and detector is not None:
            await socket.send_json({"type": "stopped", "session_id": session_id})
            await socket.close()
            return
        else:
            raise error("Unsupported control or invalid session state.")


app = create_app()
