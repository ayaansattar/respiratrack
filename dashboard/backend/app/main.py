import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StaticError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from .config import RAILWAY_HEALTH_HOST, Settings

ROOT = Path(__file__).resolve().parents[3]
DIST = ROOT / "dashboard" / "frontend" / "dist"
SAMPLES = {
    "clusters": "synthetic_cough_clusters.wav",
    "mixed": "synthetic_mixed_speech.wav",
    "noisy": "synthetic_noisy.wav",
}
MAX_SESSIONS = 2
IDLE_TIMEOUT = 20
PUBLIC_SESSION_TIMEOUT = 15 * 60
MAX_REPLAY_SECONDS = 5 * 60
RESERVED_PATHS = {"api", "assets", "health", "ws"}
LOG = logging.getLogger("uvicorn.error")


def load_model():
    from .inference import Model, ProtocolError

    return Model(), ProtocolError


@asynccontextmanager
async def lifespan(app):
    app.state.sessions = 0
    app.state.pool = ThreadPoolExecutor(max_workers=MAX_SESSIONS, thread_name_prefix="detector")
    app.state.model = None
    started = perf_counter()
    try:
        app.state.model, app.state.protocol_error = await asyncio.get_running_loop().run_in_executor(
            app.state.pool, load_model
        )
        LOG.info("RespiraTrack model ready in %.2fs", perf_counter() - started)
    except Exception:
        LOG.exception("RespiraTrack could not load the model. Check dashboard dependencies and out/.")
    try:
        yield
    finally:
        app.state.pool.shutdown(cancel_futures=True)


def create_app(settings=None, dist=DIST, samples=ROOT / "samples"):
    settings = settings or Settings.from_env()
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    static = StaticFiles(directory=dist) if dist.is_dir() else None

    @app.middleware("http")
    async def browser_headers(request, call_next):
        host = request.headers.get("host", "").partition(":")[0]
        if host == RAILWAY_HEALTH_HOST and (request.method != "GET" or request.scope["path"] != "/health"):
            return PlainTextResponse("Invalid host header", status_code=400)
        response = await call_next(request)
        response.headers["Permissions-Policy"] = "microphone=(self), camera=(), geolocation=()"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/health")
    async def readiness():
        model_ready = app.state.model is not None
        frontend_ready = static is not None and (dist / "index.html").is_file()
        return JSONResponse({"model_ready": model_ready, "frontend_ready": frontend_ready},
                            status_code=200 if model_ready and frontend_ready else 503,
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def health():
        ready = app.state.model is not None
        return JSONResponse({"model_ready": ready}, status_code=200 if ready else 503,
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/samples")
    async def available_samples():
        return {"samples": [key for key, name in SAMPLES.items() if (samples / name).is_file()]}

    @app.get("/api/samples/{sample_id}")
    async def sample(sample_id: str):
        name = SAMPLES.get(sample_id)
        if name is None or not (path := samples / name).is_file():
            raise HTTPException(404, "Recording is unavailable.")
        return FileResponse(path, media_type="audio/wav")

    @app.api_route("/", methods=["GET", "HEAD"])
    async def index():
        if static is not None and (dist / "index.html").is_file():
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
        return PlainTextResponse("Build the frontend with npm run build or use the Vite dev server.", 503)

    @app.websocket("/ws")
    async def stream(socket: WebSocket):
        if not settings.allows_socket(socket.headers.get("host"), socket.headers.get("origin"), socket.url.scheme):
            await socket.close(1008)
            return

        await socket.accept()
        if app.state.model is None:
            await send_error(socket, "model_unavailable", "The inference service is unavailable. Try again shortly.", 1011)
            return
        if app.state.sessions >= MAX_SESSIONS:
            LOG.warning("Inference session refused: capacity reached")
            await send_error(socket, "busy", "All inference sessions are in use. Try again when a session ends.", 1013)
            return

        app.state.sessions += 1
        LOG.info("Inference connection opened (%d active)", app.state.sessions)
        try:
            await serve(socket, app.state, hosted=bool(settings.public_origins))
        except WebSocketDisconnect:
            pass
        except TimeoutError:
            await send_error(socket, "timeout", "Audio input timed out. Start a new session.", 1008)
        except SessionLimit as error:
            LOG.info("Inference session limit reached: %s", error)
            await send_error(socket, "session_limit", str(error), 1008)
        except app.state.protocol_error as error:
            await send_error(socket, "protocol", str(error), 1008)
        except Exception:
            LOG.exception("Dashboard inference session failed")
            await send_error(socket, "inference_failed", "The server could not process this session. Start a new session to retry.", 1011)
        finally:
            app.state.sessions -= 1
            LOG.info("Inference connection closed (%d active)", app.state.sessions)

    # The last HTTP route handles static files and browser navigation only.
    @app.api_route("/{path:path}", methods=["GET", "HEAD"])
    async def frontend(request: Request, path: str):
        prefix = path.split("/", 1)[0]
        if static is None or prefix in RESERVED_PATHS - {"assets"}:
            raise HTTPException(404)
        try:
            response = await static.get_response(path, request.scope)
        except StaticError as error:
            if (error.status_code != 404 or prefix == "assets" or Path(path).suffix
                    or "text/html" not in request.headers.get("accept", "")):
                raise
            return await index()
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable" if prefix == "assets" else "no-cache"
        )
        return response

    return app


class SessionLimit(Exception):
    pass


async def send_error(socket, code, message, close_code):
    try:
        await socket.send_json({"type": "error", "code": code, "message": message})
        await socket.close(close_code)
    except (WebSocketDisconnect, OSError):
        pass


async def serve(socket, state, hosted=False):
    from .inference import HOP, SR

    error = state.protocol_error
    session_id = uuid4().hex
    detector = None
    replay = False
    paused = False
    sequence = 0
    loop = asyncio.get_running_loop()
    deadline = loop.time() + PUBLIC_SESSION_TIMEOUT if hosted else None
    # Permit normal network bursts while keeping sustained public compute at real-time pace.
    bytes_per_second = SR * 4
    burst = 2 * bytes_per_second
    budget = burst
    last_frame = loop.time()
    await socket.send_json({
        "type": "ready", "protocol": 1, "sample_rate": SR, "chunk_samples": HOP,
        "encoding": "f32le", "episode_gap_s": state.model.episode_gap,
    })
    while True:
        now = loop.time()
        remaining = (deadline - now) if deadline is not None else float("inf")
        timeout = remaining if paused else min(remaining, IDLE_TIMEOUT)
        try:
            if remaining <= 0:
                raise TimeoutError
            frame = await asyncio.wait_for(socket.receive(), timeout=None if timeout == float("inf") else timeout)
        except TimeoutError:
            if deadline is not None and loop.time() >= deadline:
                raise SessionLimit("This session reached its time limit. Start a new session to continue.") from None
            raise
        if frame["type"] == "websocket.disconnect":
            return
        if (audio := frame.get("bytes")) is not None:
            if detector is None:
                raise error("Start a session before sending audio.")
            if replay and detector.samples + len(audio) // 4 > MAX_REPLAY_SECONDS * SR:
                raise SessionLimit("Choose a WAV file up to five minutes long.")
            if hosted:
                now = loop.time()
                budget = min(burst, budget + (now - last_frame) * bytes_per_second) - len(audio)
                last_frame = now
                if budget < 0:
                    raise SessionLimit("Audio was sent too quickly. Start a new session to continue.")
            # A replay may deliver the last queued worklet frame after pause.
            update = await loop.run_in_executor(state.pool, detector.push, audio)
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
