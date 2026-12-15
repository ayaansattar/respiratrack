# Deploy RespiraTrack on Render

One Docker web service builds the React dashboard and serves it, the HTTP API, and `/ws` from FastAPI. Render terminates HTTPS. The dashboard captures the visitor’s microphone or decodes their WAV in the browser, then streams 100 ms of mono 16 kHz Float32 audio at a time through a same-origin WebSocket. The frozen detector uses one-second windows with a 100 ms hop. The image contains the existing `out/clip_model.joblib` and `out/detector_config.json`, plus the four runtime modules under `src/`. The artifact uses scikit-learn 1.9.1. Node is required only during the Docker build.

## Run the production image locally

Run these commands from the repository root.

```sh
docker build --platform linux/amd64 -t respiratrack .
docker run --rm -p 127.0.0.1:8000:10000 respiratrack
```

Open [the local Docker dashboard](http://127.0.0.1:8000) and check [readiness](http://127.0.0.1:8000/health). Use another host port if port 8000 is already occupied. No microphone, source checkout, or local model mount is needed by the container. The image runs as UID 10001 with one Uvicorn process, and its Numba cache lives under `/app/cache`. For local development and bundled replay, use the [dashboard guide](README.md).

| Environment variable | Purpose |
| --- | --- |
| `PORT` | Render sets this to `10000` in the Blueprint. The container also defaults to `10000`. Local development defaults to `8000`. |
| `RESPIRATRACK_HOST` | Set to `0.0.0.0` by the image. The local launcher defaults to `127.0.0.1`. |
| `RENDER_EXTERNAL_URL` | Render supplies the service’s HTTPS origin automatically. The app uses it for WebSocket origin and Host validation. |
| `RESPIRATRACK_PUBLIC_URL` | Optional additional HTTPS origin for an explicitly configured custom domain, without a path. If Render probes that domain, it must be allowed here. |

`GET /health` returns HTTP 200 after the frontend and model are ready, or HTTP 503 if either is unavailable. `GET /api/health` checks model readiness independently for frontend development. Configure Render to check `/health`.

## Create the free service

1. Sign in to the [Render Dashboard](https://dashboard.render.com/). Select **New → Blueprint** and connect `ayaansattar/respiratrack`. If Render does not list the repository, have the repository owner or an authorized administrator grant the [Render GitHub App](https://github.com/apps/render/installations/new) access to it. GitHub push access alone does not grant the app access.
2. Select `feat/web-deployment` to deploy the review branch for the presentation, or `main` once the PR is merged. Set **Blueprint Path** to `render.yaml`. The web service follows the selected Blueprint branch.
3. Confirm the plan contains exactly one Docker web service named `respiratrack` on **Free**, in Virginia, with repository-root build context, `./Dockerfile`, `/health`, and auto-deploy on commits. Select **Deploy Blueprint**. The Blueprint contains no secrets or paid resources.
4. Wait for the service’s **Deploys** tab to show a live deploy. Copy the actual HTTPS URL from Render and confirm that `/health` responds with `{"model_ready":true,"frontend_ready":true}`. Share that verified URL.

If you create the service manually instead, use **New → Web Service**, connect the same repo and branch, choose **Docker** and **Free**, leave Root Directory and Docker Command blank, use `./Dockerfile`, and set the health check path to `/health`. [Render Blueprint setup](https://render.com/docs/infrastructure-as-code) · [Render Docker setup](https://render.com/docs/docker) · [GitHub access](https://render.com/docs/git-provider)

## Presentation acceptance

- From an independent device, open the actual HTTPS URL in Chrome or Edge. Check that the page loads and a direct refresh works. Try Safari on macOS separately.
- Click **Start monitoring**, allow the microphone, speak, cough or clear your throat, and look for activity and classification updates. Browser permission is requested on click. Verify **Stop monitoring** releases the device and **Reset** clears the session.
- In **Audio replay**, choose **Open WAV**, select a recording you are authorized to share, then click **Play recording**. The browser accepts 16-bit or 24-bit PCM WAV, mono or stereo, up to 32 MiB and five minutes. Check sound, progress, **Stop replay**, **Resume replay**, and **Reset**.
- Open a second browser session while the first is active and verify the counters and controls remain independent. Model labels may vary with the audio, microphone and room.

The public image ships without repository recordings. Synthetic streams can still incorporate course-source recordings, and public redistribution approval for those clips has not been established. To publish an approved demo, add only the specific cleared WAV to the Docker context and image, and register it in the backend and frontend sample catalogs. The local checkout still serves its bundled samples.

## Operations and privacy

Audio is sent to the same-origin inference service for analysis. The original WAV stays in the browser, and the server receives decoded audio frames over WSS. Audio and session results are held in memory. The service writes neither recordings nor event history to persistent storage. There are no accounts, shared session histories, or analytics. Use only audio you have permission to process. This is a CS328 research prototype and its classifications can be wrong.

The service supports two independent sessions per instance. An active connection expires after 20 seconds without audio or controls. A paused replay keeps its session until it resumes, disconnects, or reaches the 15-minute hosted connection limit. The Free plan can spin down after 15 minutes of inactivity and may take around a minute to wake. Open the site and run a short test before the presentation. [Render Free limits](https://render.com/docs/free)

The Free profile fell behind in local Docker with both one browser replay and two concurrent streams. The next Render plan, `0.5c-512mb` (Starter), is the smallest profile that passed the concurrent and browser tests. Rehearse on the actual Free service before relying on it. If it falls behind and a paid service is approved, set the Blueprint's plan to `0.5c-512mb` and apply that update. [Render compute plans](https://render.com/docs/compute-plans)

If the site stays unavailable, check deploy logs for model startup and confirm the instance is still on the expected branch and plan. If the microphone is denied, use the browser’s site permissions to allow it and retry. If inference is busy, stop an unused session or wait for a slot. If the socket disconnects, start a fresh session. If a WAV cannot be decoded, export it as standard 16-bit PCM WAV.

## Developer verification

Run these checks with the local [dashboard dependencies](README.md) installed.

```sh
(cd dashboard/backend && python -B -m pytest -q)
npm --prefix dashboard/frontend run lint
npm --prefix dashboard/frontend test
npm --prefix dashboard/frontend run build
(cd dashboard/frontend && npm run test:e2e)
```

With the production Docker image running on loopback, run the same browser tests with `PLAYWRIGHT_TARGET_URL=http://127.0.0.1:8000` and `PLAYWRIGHT_WITHOUT_SAMPLES=1`. The suite uses local repository audio fixtures and restricts test targets to loopback. Use the independent-device acceptance checks above for the public deployment.

### Measured on local Docker Desktop

The Linux/amd64 image built and ran on an Apple Silicon Mac through x86 emulation. The final image reported 1.02 GB in Docker's image inspection. Model readiness at 0.1 CPU took 32.91 and 78.30 seconds in two runs after adding build-time kernel compilation, versus 116.71 seconds in the earlier image. At 0.5 CPU, model readiness took 4.11 seconds and the container used about 294 MiB idle and 301 MiB at peak during the two-stream benchmark. These are local measurements under CPU limits, so repeat the checks on Render before the presentation.

At 0.5 CPU, two 60-second recordings streamed concurrently over WSS in 60.30 and 60.36 seconds, including finalization. Per-frame round-trip p95 was 37.34 ms and 36.54 ms. The final counts were 5 coughs, 1 throat clear and 1 episode for Cough clusters, and 2 coughs, 3 throat clears and 0 episodes for Mixed speech. A third concurrent connection received a capacity error, and a new session could connect after the first two ended. In a separate 1-CPU container run, model processing for 600 chunks averaged 4.56 ms per chunk with a 9.46 ms p95.

The 31 backend tests and 11 frontend tests passed. Five Chrome tests passed against the local build and five passed against the final Docker image through a loopback TLS proxy. WebKit also passed a local WAV replay, pause, resume and reset smoke test. The Blueprint passed Render's published JSON Schema. The real Render URL, physical microphone, classroom network, Windows, native Safari and Edge remain acceptance checks.
