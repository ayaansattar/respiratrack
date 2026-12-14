# Live demo dashboard: brief

**Goal:** a window that listens to the laptop microphone and shows, in real time, what the RespiraTrack detector
hears and counts. It is shown live during the 8-minute presentation (about 45 seconds of demo), with a file-replay
mode as the backup.

## What is already done
- `src/streaming.py`: **`StreamingDetector`**, the whole model + detector in real time. You do not need to touch the model.
- `demo/live.py`: working terminal version (live mic and file replay). Start from this; replace `on_update()` with drawing.
- `samples/`: three 60 s test recordings with their true event times (`*_labels.txt`: start, end, label).

Check your setup first (no microphone needed):
```
pip install -r requirements.txt
python demo/live.py --file samples/synthetic_cough_clusters.wav --fast
```
You should see 6 events and `final counts: {'cough': 5, 'throat_clear': 1, 'episodes': 1}` (the file has 7 true coughs; one is called a throat clear and one is missed).

## The API
```python
from streaming import StreamingDetector
det = StreamingDetector()            # loads out/clip_model.joblib and out/detector_config.json (~1 s)
u = det.push(chunk)                  # chunk: float32 mono audio at 16 kHz, any length (100 ms = 1600 samples is ideal)
u['probs']        # {'cough': 0.82, 'throat_clear': 0.11, 'speech': 0.03, 'background': 0.04} for the newest window, or None
u['new_events']   # events confirmed during this call: [{'label': 'cough', 'time_s': 41.3, 'p': 0.9, 'end_s': 41.5,
                  #                                   'episode_started': True (only on the 2nd cough of an episode)}]
u['counts']       # {'cough': 4, 'throat_clear': 2, 'episodes': 1}
u['level_db']     # loudness of the newest 100 ms, dBFS (about -60 quiet room, -20 loud)
u['time_s']       # seconds since start
det.reset()       # clears counts and history (bind to a key or button)
```
- Events are confirmed about **1-1.5 s after they happen** (the detector waits for the burst to end). Draw the marker
  at `time_s`, which is in the past, not at "now".
- `push()` takes about 15 ms per 100 ms chunk on a laptop, so call it from the UI loop or a worker thread, not in the audio callback.
- Live microphone: `sounddevice.InputStream(samplerate=16000, channels=1, blocksize=1600, dtype='float32')` (see `demo/live.py`).

## Layout (suggested)
```
+--------------------------------------------------------+-----------------+
| LIVE - last 15 s: loudness trace (u['level_db'])        |  COUGHS      4  |
| event markers at time_s: blue = cough,                  |  THROAT      2  |
| orange = throat clear, bracket = episode                |  EPISODES    1  |
+--------------------------------------------------------+                 |
| Right now: 4 horizontal bars from u['probs']            |  Event log      |
|   cough / throat clear / speech / background            |  00:41 cough    |
|                                                         |  00:58 throat   |
+--------------------------------------------------------+-----------------+
  Mode: LIVE MIC | REPLAY <file>      [R] reset    [Q] quit
```
Colours used in the slides: cough `#257de0`, throat clear `#f47230`, speech `#00b894`, background `#8a8a8a`.
Big counters and a large font: the audience sees it on a projector.

## Requirements
1. Live mode (default) and replay mode (`--file path.wav`, playing the audio through the speakers so the audience hears it).
2. Updates at least 10 times per second; no freezing.
3. A reset key, so the counts start at zero for the demo.
4. Runs on Windows from one command, e.g. `python demo/dashboard.py`.

## Tool choice
Any is fine. Simplest robust options: **matplotlib** with `FuncAnimation` (no new dependencies), or **PyQtGraph**
(smoothest). Streamlit and Dash are awkward for 10 Hz microphone streaming.

## Demo script (for testing)
1. Silence for 3 s: nothing happens. 2. Say a sentence: the speech bar rises, counts unchanged.
3. Cough twice quickly: 2 coughs + 1 episode. 4. Clear your throat: throat clear +1.

## Notes
- The model file needs **scikit-learn 1.9.1** (pinned in requirements.txt); other versions may refuse to load it.
- Throat clears are the weakest class, and the classroom microphone is a new setting, so expect occasional misses.
  Keep replay mode ready.
