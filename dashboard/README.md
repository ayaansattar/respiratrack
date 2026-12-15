# RespiraTrack dashboard

RespiraTrack is a CS328 research demonstration for live acoustic monitoring. The dashboard shows confirmed coughs, throat clears and cough episodes, a 15-second loudness trace, and the latest classifier probabilities. Replay plays a bundled or local WAV through the speakers while running the same streaming detector.

See the [ready dashboard](screenshots/ready.webp) and [active replay](screenshots/replay.webp).
For the Docker image and public HTTPS setup, see the [Render deployment guide](DEPLOYMENT.md).

The model can miss or misclassify sounds, especially throat clears. Microphone acoustics, distance, room noise and device processing can change the results. The application provides no clinical diagnosis.

## Install and run

Use standard 64-bit Python **3.14**, Node.js **22.12+** (22.x), **24.x**, or **26+**, and a current desktop Chrome or Edge. Start in the repository root. Installation needs internet access. The built application runs offline.

### macOS

```sh
python3.14 -m venv dashboard/.venv
source dashboard/.venv/bin/activate
python -m pip install -r dashboard/backend/requirements.txt
npm --prefix dashboard/frontend ci
npm --prefix dashboard/frontend run build
cd dashboard/backend
python -B -m app
```

### Windows PowerShell

```powershell
py -3.14 -m venv dashboard/.venv
.\dashboard\.venv\Scripts\python.exe -m pip install -r dashboard/backend/requirements.txt
npm.cmd --prefix dashboard/frontend ci
npm.cmd --prefix dashboard/frontend run build
Set-Location dashboard/backend
..\.venv\Scripts\python.exe -B -m app
```

Open [the dashboard](http://127.0.0.1:8000) in Chrome or Edge. After setup, run the last two commands for your platform to start the server from the repository root. On macOS, activate the virtual environment first. Press Ctrl+C in the server terminal to stop it.

For frontend development, keep FastAPI running and run `npm --prefix dashboard/frontend run dev` from the repository root in a second terminal. Open [the Vite development server](http://127.0.0.1:5173). Vite proxies `/api` and `/ws` to FastAPI using the page’s origin.

## Use the dashboard

- **Live microphone.** Click **Start monitoring** and select **Allow** when the browser asks for microphone access. The status changes to **Monitoring** when the server processes the first audio frame. **Stop monitoring** releases the microphone immediately and keeps confirmed results on screen. Starting again opens a fresh session.
- **Replay.** Switch to **Audio replay**, select **Cough clusters**, **Mixed speech** or **Noisy recording**, then click **Play recording**. **Open WAV** also accepts mono or stereo 16-bit or 24-bit PCM WAVs up to 32 MiB and five minutes. **Stop replay** pauses playback. **Resume replay** continues from that position with the same counts and detector state. At the end, **Confirming events** means the server is checking the last portion of the recording.
- **Reset.** Reset ends any active capture or playback and clears the counters, elapsed time, chart, probabilities, and event log. Switching modes or selecting a different recording also clears the session.

For a roughly 45-second demo, start monitoring, leave three seconds of quiet, say a short sentence, cough twice within two seconds, then clear your throat. Allow time for confirmation, then show the counters and historical event markers. The window probabilities update before the detector confirms events. The mixed recording has a first confirmed event near 7 seconds of recording time. The cough-clusters recording shows an episode near 47 seconds of recording time after the confirmation delay.

## Architecture and privacy

```text
Microphone or Web Audio replay
  → AudioWorklet → mono 16 kHz Float32 in 100 ms frames
  → same-origin WebSocket → FastAPI → existing StreamingDetector
  → probabilities, counts, loudness and confirmed events → React dashboard
```

The worklet reads the AudioContext’s actual sample rate. Microphone input uses a continuous fractional-rate, low-pass FIR resampler with persistent phase and sample history between blocks. The browser decodes replay in a 16 kHz AudioContext. The same replay worklet writes the decoded audio to the speaker output and sends its downmixed samples to inference on the same rendering clock. The live worklet’s speaker output is silent.

Live mode requests a mono input with automatic gain control, noise suppression and echo cancellation disabled. Browsers and audio drivers may still apply processing. The toolbar shows the AudioContext rate and indicates if the track reports enabled processing. Its tooltip shows the microphone’s reported rate and channel count when available.

FastAPI binds to IPv4 loopback for local development. In Docker it listens on all container interfaces and uses the host's configured port. It validates the browser’s WebSocket origin in both modes. Local WAV files are validated and decoded in the browser, then their mono audio is streamed to the same-origin inference process. On Render this sends audio to the hosted server over WSS. The service holds audio in bounded memory buffers and stores no recordings or derived session data. The public image excludes repository recordings. No external APIs, fonts or telemetry are used.

The server loads and warms the original serialized model and detector settings once per process. The artifact requires scikit-learn 1.9.1. Each session gets independent streaming state and one ordered inference operation at a time in a two-thread executor. The adapter retains only the detector’s most recent confirmed event internally because the streaming detector uses that entry to suppress duplicates. Detector counts and cough run state remain authoritative. The frontend holds a rolling chart history and at most 64 event rows. If inference falls more than eight frames behind, the browser ends the session and reports the overload.

### Timing and finalization

Confirmed event markers use the detector’s peak timestamp, which typically precedes confirmation by 1–1.5 seconds. The E4 detector confirms a cough episode on the second cough in a run when the gap between the preceding cough’s end and the next cough’s onset is at most two seconds. The chart marks the confirming cough since the streaming API supplies no episode boundary.

On natural replay completion, the server pads a partial final frame to the 100 ms grid and advances the detector with 1.7 seconds of silence. This gives the underlying 1.2-second confirmation delay and 0.5-second update interval time to run. The added audio is used for inference only. The progress bar, timer, loudness trace and class bars end with the recorded audio. Padding can affect the model’s final rolling context. Pausing suspends the Web Audio clock and keeps the socket and detector open. Reset or switching modes closes the session.

The offline E4 path analyzes the whole recording. The streaming path uses an eight-second rolling context and confirms events incrementally. Both produced the same event labels, peak timestamps and counts on these three bundled files. That comparison applies to these samples. Other audio may yield different results between the two paths.

### WebSocket protocol v1

`/ws` starts with a JSON `ready` message specifying `protocol`, `encoding`, `sample_rate`, `chunk_samples` and `episode_gap_s`.

| Client message | Server reply |
| --- | --- |
| `{"type":"start","mode":"live"}` or mode `replay` | `started` with a unique `session_id` |
| Binary mono Float32 LE, exactly 1,600 samples for live and replay, with a short final frame allowed for replay | `update` with session ID, sequence, input time in seconds, level in dBFS, nullable window probabilities, confirmed events, and cumulative counts |
| `{"type":"pause"}` or `{"type":"resume"}` for replay | `paused` or `resumed` with the same session ID and continuous audio sequence |
| `{"type":"reset"}` | `reset` with a new session ID. The next sequence starts at 1. The dashboard’s Reset button closes the socket to clear queued audio as well. |
| `{"type":"stop"}` | `stopped`, then a normal close |
| `{"type":"finish"}` for replay | `completed` with recorded duration, separate padding duration, final events and counts, then a normal close |

Control messages are capped at 256 characters and WebSocket messages at 6,400 bytes. Samples must be finite and in `[-1, 1]`. Invalid input or an inference failure yields a structured `error` where the socket permits it. Sessions time out after 20 seconds without input unless replay is paused. Hosted connections also have a 15-minute limit, including pauses, and stream at real-time pace with a short burst allowance. The browser requires a fresh session after a disconnect.

## Verification

From the repository root, with the macOS virtual environment active:

```sh
python -m pip install -r dashboard/backend/requirements-test.txt
(cd dashboard/backend && python -B -m pytest -q)
npm --prefix dashboard/frontend run typecheck
npm --prefix dashboard/frontend run lint
npm --prefix dashboard/frontend test
npm --prefix dashboard/frontend run build
(cd dashboard/frontend && npx playwright install chromium && npm run test:e2e)
```

To use an installed browser on macOS, run `PLAYWRIGHT_CHANNEL=chrome npm --prefix dashboard/frontend run test:e2e` or set the channel to `msedge`. On Windows, run backend tests from `dashboard/backend` with `..\.venv\Scripts\python.exe -B -m pytest -q`. For Playwright, add the virtual environment’s `Scripts` directory to PATH in that PowerShell session so the test server can find `python`. The suite starts FastAPI if port 8000 is free. Build the frontend first. Chrome screenshots and any failed traces are saved under `dashboard/frontend/test-results/`.

Original smoke test, run from the project root with the inference dependencies installed:

```sh
python -B demo/live.py --file samples/synthetic_cough_clusters.wav --fast
```

### Measured sample results

Each sample is 60 seconds. Timings are for warmed detector inference over 600 consecutive 100 ms chunks, including adapter validation and excluding browser, network, initialization and finalization. Measured on Apple Silicon macOS 27.0.1 with Python 3.14.6.

| Bundled WAV | Coughs | Throat clears | Episodes | Mean per chunk | 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cough clusters | 5 | 1 | 1 | 2.34 ms | 4.82 ms |
| Mixed speech | 2 | 3 | 0 | 2.37 ms | 4.84 ms |
| Noisy recording | 4 | 3 | 0 | 2.37 ms | 4.80 ms |

The original terminal command returned 5 coughs, 1 throat clear and 1 episode. The backend integration test also cuts the clusters recording at 23.73 seconds and verifies finalization confirms the pending event at 23.30 seconds while keeping the recorded duration at 23.73 seconds.

On macOS, 31 Pytest tests, 11 Vitest tests, and five local Playwright tests passed. Type checking, linting and the production build passed. Chrome verified real 60-second replay with pause and resume, audible signal in the browser’s output graph, confirmed historical timestamps, microphone denial, simulated microphone cleanup, reconnect and reset. Idle and replay states fit at 1280 × 720, 1440 × 900 and 1920 × 1080. See the [deployment verification](DEPLOYMENT.md#measured-on-local-docker-desktop) for the HTTPS container results. Physical microphone, classroom projection, Windows and Edge still need manual verification.

## Troubleshooting

- **Microphone denied or missing.** Open the site settings beside the address bar, set Microphone to Allow, and retry. Check the selected input and OS permission for Chrome or Edge. Try replay while resolving device access.
- **Server page asks for a frontend build.** Run `npm --prefix dashboard/frontend run build` from the repository root and restart FastAPI.
- **Model unavailable.** Check the server log, reinstall `dashboard/backend/requirements.txt` with Python 3.14, and verify that the clone contains `out/clip_model.joblib` and `out/detector_config.json`.
- **Session busy or slow.** Close other dashboard tabs or CPU-intensive applications and retry. Check that the terminal is running one dashboard instance on port 8000.
- **Replay is silent or a file is refused.** Check the tab, system output and volume. Try one of the bundled recordings. For a local file, export standard 16-bit PCM WAV.
