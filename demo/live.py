"""Minimal live / replay runner: the starting point for the dashboard. Prints events and counts in the terminal.

    python demo/live.py                       # live microphone (needs: pip install sounddevice)
    python demo/live.py --file samples/synthetic_cough_clusters.wav           # replay a file in real time
    python demo/live.py --file samples/synthetic_cough_clusters.wav --play    # ... and play it through the speakers
    python demo/live.py --file samples/synthetic_cough_clusters.wav --fast    # as fast as possible (no waiting)

The dashboard should replace on_update() with drawing code; everything else stays the same.
"""
import argparse, os, sys, time, queue
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np
from streaming import StreamingDetector

SR, CHUNK = 16000, 1600          # 100 ms chunks


def on_update(u):
    """Called every 100 ms with the detector's latest state. Replace with dashboard drawing."""
    for e in u['new_events']:
        tag = '  <- episode' if e.get('episode_started') else ''
        print(f"[{u['time_s']:6.1f}s] {e['label'].upper():<13} at {e['time_s']:6.2f}s (p={e['p']:.2f}){tag}   "
              f"counts: coughs={u['counts']['cough']} throat_clears={u['counts']['throat_clear']} episodes={u['counts']['episodes']}",
              flush=True)


def run_file(path, play, fast):
    import librosa
    x, _ = librosa.load(path, sr=SR, mono=True); det = StreamingDetector()
    if play:
        import sounddevice as sd; sd.play(x, SR)
    t0 = time.time()
    for i in range(0, len(x), CHUNK):
        on_update(det.push(x[i:i + CHUNK]))
        if not fast:                                  # keep pace with real time
            wait = (i + CHUNK) / SR - (time.time() - t0)
            if wait > 0: time.sleep(wait)
    print('final counts:', det.counts)


def run_mic():
    import sounddevice as sd
    det = StreamingDetector(); q = queue.Queue()
    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())
    print('Listening... Ctrl+C to stop. Cough, clear your throat, or talk.')
    with sd.InputStream(samplerate=SR, channels=1, blocksize=CHUNK, dtype='float32', callback=cb):
        try:
            while True: on_update(det.push(q.get()))
        except KeyboardInterrupt:
            print('\nfinal counts:', det.counts)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--file'); ap.add_argument('--play', action='store_true'); ap.add_argument('--fast', action='store_true')
    a = ap.parse_args()
    run_file(a.file, a.play, a.fast) if a.file else run_mic()
