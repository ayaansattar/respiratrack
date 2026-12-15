# RespiraTrack
Detecting and counting coughs and throat clears in continuous phone audio. CS328 final project (Ayaan Sattar, Gaurang Patil).

A classifier trained on 1-second clips (A4 class data + FluSense + ESC-50 background) is turned into an event
detector: 1 s windows every 100 ms, a loudness gate, burst splitting, re-classification and merging (stage "E4"),
and cough episodes (>= 2 coughs within 2 s).

## Quick start
```
pip install -r requirements.txt
python demo/live.py --file samples/synthetic_cough_clusters.wav --fast   # streaming detector on a sample
python src/detect_file.py results samples/synthetic_mixed_speech.wav     # offline: events, timeline PNG, scores
```
**Using the browser dashboard?** See the [dashboard guide](dashboard/README.md) for local setup or the [Railway deployment guide](dashboard/DEPLOYMENT.md) for one-service HTTPS hosting and the Render fallback. [DASHBOARD.md](DASHBOARD.md) describes the original detector integration.

## Layout
| Path | Contents |
|---|---|
| `src/` | Pipeline: data prep, features (`features.py`), training, detector (`detector.py`), streaming (`streaming.py`), evaluation |
| `out/` | Final model `clip_model.joblib` + frozen `detector_config.json` + result tables |
| `out_a4only/` | Comparison model trained without FluSense |
| `demo/live.py` | Live microphone / replay runner (terminal) |
| `dashboard/` | Browser microphone monitoring, WAV replay, and the FastAPI inference service |
| `samples/` | 60 s test audio with true event times |
| `figs/`, `slides/` | Figures and the presentation draft (`slides/build_deck.js` regenerates it) |
| `RespiraTrack.ipynb` | Notebook walking through the whole project |
| `data/` | Datasets (not in git; see `data/README.md`) |

## Results (held-out tests, run once with frozen settings)
- Clip classifier: 89.3% on A4 test clips, 71.0% on real-world FluSense windows.
- Detector, synthetic test streams: E4 F1 0.67 and 1.8 false alarms/min, vs naive E2 0.41 and 11.4/min.
- Our phone recordings: see the notebook / slides.
