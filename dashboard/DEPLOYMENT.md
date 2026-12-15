# Deploy RespiraTrack on Railway

One Docker web service builds the React dashboard and serves it, the HTTP API, and `/ws` from FastAPI. Railway terminates HTTPS. Render is the fallback. The dashboard captures the visitor’s microphone or decodes their WAV in the browser, then streams 100 ms of mono 16 kHz Float32 audio at a time through a same-origin WebSocket. The frozen detector uses one-second windows with a 100 ms hop. The image contains the existing `out/clip_model.joblib` and `out/detector_config.json`, plus the four runtime modules under `src/`. The artifact uses scikit-learn 1.9.1. The Docker build uses Node for the frontend. The running service uses Python.

## Run the production image locally

Run these commands from the repository root.

```sh
docker build --platform linux/amd64 -t respiratrack .
docker run --rm -p 127.0.0.1:8000:10000 respiratrack
```

Open [the local Docker dashboard](http://127.0.0.1:8000) and check [readiness](http://127.0.0.1:8000/health). Use another host port if port 8000 is already occupied. No microphone, source checkout, or local model mount is needed by the container. The image runs as UID 10001 with one Uvicorn process, and its Numba cache lives under `/app/cache`. For local development and bundled replay, use the [dashboard guide](README.md).

| Environment variable | Purpose |
| --- | --- |
| `PORT` | Railway injects this automatically. The container defaults to `10000` when it is absent, and local development defaults to `8000`. The Render Blueprint explicitly sets `10000`. |
| `RESPIRATRACK_HOST` | Set to `0.0.0.0` by the image. The local launcher defaults to `127.0.0.1`. |
| `RAILWAY_PUBLIC_DOMAIN` | Railway supplies the public hostname after a domain is assigned. The app derives the trusted HTTPS origin from it. |
| `RAILWAY_SERVICE_ID` | Railway supplies this even before public setup. It enables the Railway probe hostname for `GET /health`. |
| `RENDER_EXTERNAL_URL` | Render supplies the service’s HTTPS origin automatically. The app uses it for WebSocket origin and Host validation. |
| `RESPIRATRACK_PUBLIC_URL` | Optional additional HTTPS origin for an explicitly configured custom domain, without a path. If Render probes that domain, it must be allowed here. |

`GET /health` returns HTTP 200 after the frontend and model are ready, or HTTP 503 if either is unavailable. `GET /api/health` checks model readiness independently for frontend development. Railway sends its deployment readiness probe to the injected port with the hostname `healthcheck.railway.app`. The app accepts that hostname for `GET /health`. No browser Origin is needed for the probe. [Railway health checks](https://docs.railway.com/deployments/healthchecks)

## Railway setup

### GitHub source with Infrastructure as Code

1. In the [Railway Dashboard](https://railway.com/dashboard), create an **Empty Project** in your Free or Trial workspace. Connect your GitHub account and grant the Railway GitHub App access to `ayaansattar/respiratrack`. If the repository is unavailable, ask an account with repository administration access to grant the app access, or use the CLI upload path below. [GitHub access requirements](https://docs.railway.com/deployments/github-autodeploys#requirements-for-autodeploy)
2. Check out `feat/web-deployment` and use Node.js 22 or later and a current [Railway CLI](https://docs.railway.com/cli#installing-the-cli). From the repository root, install the tooling, authenticate, and link the empty project and its production environment.

   ```sh
   npm ci --prefix .railway
   railway login
   railway link
   railway config plan
   railway config apply
   ```

   Review the plan before applying it. The TypeScript spec defines one service named `respiratrack`, with GitHub source `ayaansattar/respiratrack` on `feat/web-deployment`, the root Dockerfile and build context, one replica, `/health` with a 300-second startup timeout, and **On Failure** with up to 10 restarts. The existing Docker command reads the injected port. The CLI applies the spec to a linked environment. Connecting a repository in the dashboard by itself leaves the spec unapplied. When you move the source to `main` after merge, update the branch in [.railway/railway.ts](../.railway/railway.ts), then plan and apply again. [Railway IaC workflow](https://docs.railway.com/infrastructure-as-code)
3. When the service is deployed, open **Settings → Networking → Public Networking → Generate Domain**, or run `railway domain --service respiratrack`. Let Railway detect the service's listening port. If the deployment started before the domain was assigned and the public Host is rejected, redeploy the service so its process receives `RAILWAY_PUBLIC_DOMAIN`. [Railway domains](https://docs.railway.com/networking/domains/working-with-domains)
4. Open the assigned HTTPS URL and confirm `/health` returns `{"model_ready":true,"frontend_ready":true}`. Then run the acceptance checks below.

For dashboard-only setup, import **GitHub Repository**, select the project repo, rename the service to `respiratrack` and set its trigger branch to `feat/web-deployment`. Leave the source root at the repository root. Railway detects the Dockerfile. In service settings use one replica, **On Failure** with 10 retries, and `/health` with 300 seconds. Leave the start command and `PORT` unset, deploy the selected branch, and generate the domain. [Railway Docker build detection](https://docs.railway.com/builds/dockerfiles) · [GitHub branch settings](https://docs.railway.com/deployments/github-autodeploys#configure-the-github-branch-for-deployment-triggers)

### CLI upload without GitHub repository authorization

Create and link an empty project as above. Use a clean checkout of `feat/web-deployment`. From the repository root, run the same IaC in upload mode, then deploy that directory.

```sh
RESPIRATRACK_RAILWAY_UPLOAD=1 railway config plan
RESPIRATRACK_RAILWAY_UPLOAD=1 railway config apply
railway up --service respiratrack
railway domain --service respiratrack
```

Use upload mode on later config applies to keep this service independent of a GitHub source. In PowerShell, set `$env:RESPIRATRACK_RAILWAY_UPLOAD = "1"` before plan and apply. The repository's `.railwayignore` limits the CLI upload to Docker build inputs. The CLI flow still requires a Railway account. [Railway CLI upload](https://docs.railway.com/cli/up)

### Capacity and expected cost

Start with one replica, a CPU ceiling of at least 0.5 vCPU, and the full 0.5 GB Free RAM allowance. The Free plan allows up to 1 vCPU, 0.5 GB RAM, and a 4 GB image per service. Start with its default CPU ceiling to allow bursts. The Trial permits up to 2 shared vCPUs and 1 GB RAM per service. The local baseline sustained two real-time streams at 0.5 CPU and about 301 MiB peak memory. At 0.1 CPU, replay fell behind. A CPU ceiling is not a throughput guarantee. Test the cloud service with two sessions and warm it before the presentation. [Free plan and trial](https://docs.railway.com/pricing/free-plan) · [Plan limits](https://docs.railway.com/pricing/plans)

Free has a $0 subscription and $5 monthly usage allowance. Trial credit is $5 once for up to 30 days. CPU, RAM, and egress draw from the credit. At the published rates, averaging 0.5 vCPU and 0.30 GB RAM for 10 active hours would use roughly $0.18 of compute credit before egress, based on a 30-day month. Actual costs depend on metered usage and awake time. Free container services can sleep after roughly 5–10 minutes without outbound traffic and stop when credit is exhausted. [Railway pricing](https://docs.railway.com/pricing)

## Render fallback

Use the same Dockerfile and `render.yaml` Blueprint.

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

The service supports two independent sessions per instance. An active connection expires after 20 seconds without audio or controls. A paused replay keeps its session until it resumes, disconnects, or reaches the 15-minute hosted connection limit. Both providers' free services can sleep when idle. On Render Free, a service may take around a minute to wake. Open the site and run a short test before the presentation. [Render Free limits](https://render.com/docs/free)

The Render Free CPU profile fell behind in local Docker with both one browser replay and two concurrent streams. The next Render plan, `0.5c-512mb` (Starter), is the smallest profile that passed the concurrent and browser tests. Rehearse on the actual Free service before relying on it. If it falls behind and a paid service is approved, set the Blueprint's plan to `0.5c-512mb` and apply that update. [Render compute plans](https://render.com/docs/compute-plans)

If the site stays unavailable, check deploy logs for model startup. On Railway, confirm the health check is `/health` and the generated domain targets the injected `PORT`. If the public page or socket is rejected following domain creation, redeploy and check that Railway lists the intended hostname in `RAILWAY_PUBLIC_DOMAIN`. For a custom public origin, set `RESPIRATRACK_PUBLIC_URL` to the exact HTTPS origin. Use the assigned HTTPS URL for microphone and WSS access. If the microphone is denied, use the browser’s site permissions to allow it and retry. If inference is busy, stop an unused session or wait for a slot. If the socket disconnects, start a fresh session. If a WAV cannot be decoded, export it as standard 16-bit PCM WAV.

## Developer verification

Run these checks with the local [dashboard dependencies](README.md) installed.

```sh
(cd dashboard/backend && python -B -m pytest -q)
npm --prefix dashboard/frontend run lint
npm --prefix dashboard/frontend run typecheck
npm --prefix dashboard/frontend test
npm --prefix dashboard/frontend run build
(cd dashboard/frontend && npm run test:e2e)
```

With the production Docker image running on loopback, run the same browser tests with `PLAYWRIGHT_TARGET_URL=http://127.0.0.1:8000` and `PLAYWRIGHT_WITHOUT_SAMPLES=1`. The suite uses local repository audio fixtures and restricts test targets to loopback. Use the independent-device acceptance checks above for the public deployment.

### Railway compatibility checks

All 35 Pytest tests, 11 Vitest tests, and five Chromium integration tests passed. Lint, type checking, the production frontend build, and the Linux/amd64 Docker build passed. The containers started with `PORT=13711` and `PORT=19341` and returned ready for Railway's probe hostname, including before domain assignment. Through the local TLS proxy, the configured Railway-style hostname served the dashboard and ran model inference over WSS. The same test rejected an unrelated origin. The Chrome suite exercised real WAV replay and simulated microphone capture through the rebuilt image. The model and detector files in the container matched the repository hashes.

Both IaC modes passed TypeScript checks and Railway SDK graph validation. The Railway CLI's live plan requires authentication to read a target environment. Public deployment, independent-device and physical microphone tests remain account-side acceptance checks. The previous capacity benchmark below was reused.

### Previous capacity measurements on local Docker Desktop

The Linux/amd64 image built and ran on an Apple Silicon Mac through x86 emulation. The final image reported 1.02 GB in Docker's image inspection. Model readiness at 0.1 CPU took 32.91 and 78.30 seconds in two runs after adding build-time kernel compilation, versus 116.71 seconds in the earlier image. At 0.5 CPU, model readiness took 4.11 seconds and the container used about 294 MiB idle and 301 MiB at peak during the two-stream benchmark. These are local measurements under CPU limits. They establish a baseline for both hosts. Repeat acceptance checks on the actual Railway deployment before the presentation.

At 0.5 CPU, two 60-second recordings streamed concurrently over WSS in 60.30 and 60.36 seconds, including finalization. Per-frame round-trip p95 was 37.34 ms and 36.54 ms. The final counts were 5 coughs, 1 throat clear and 1 episode for Cough clusters, and 2 coughs, 3 throat clears and 0 episodes for Mixed speech. A third concurrent connection received a capacity error, and a new session could connect after the first two ended. In a separate 1-CPU container run, model processing for 600 chunks averaged 4.56 ms per chunk with a 9.46 ms p95.

The 31 backend tests and 11 frontend tests passed. Five Chrome tests passed against the local build and five passed against the final Docker image through a loopback TLS proxy. WebKit also passed a local WAV replay, pause, resume and reset smoke test. The Blueprint passed Render's published JSON Schema. The real Render URL, physical microphone, classroom network, Windows, native Safari and Edge remain acceptance checks.
