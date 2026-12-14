"""Real-time wrapper around the frozen RespiraTrack detector (for the live dashboard).

Feed audio in any chunk size (16 kHz mono float32). Every 100 ms of new audio produces one new window prediction.
Every `update_every` seconds the E4 detector is re-run on a rolling buffer, and events whose peak is at least
`confirm_delay` seconds old are confirmed exactly once. Typical delay between a cough and its confirmation: ~1-1.5 s.

    from streaming import StreamingDetector
    det = StreamingDetector()                    # loads out/clip_model.joblib + out/detector_config.json
    for chunk in mic_chunks():                   # e.g. sounddevice callback, 1600 samples each
        update = det.push(chunk)
        update['probs']        # latest window's class probabilities, e.g. {'cough': .82, ...} (None at start)
        update['new_events']   # list of confirmed events: {'label', 'time_s', 'p'}  (time since start)
        update['counts']       # {'cough': n, 'throat_clear': n, 'episodes': n}
        update['level_db']     # loudness of the newest 100 ms
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from features import features, NAMES
from detector import detect, WIN, HOP, SR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class StreamingDetector:
    def __init__(self, model_dir='out', buffer_s=8.0, update_every=0.5, confirm_delay=1.2):
        d = os.path.join(ROOT, model_dir)
        self.M = joblib.load(os.path.join(d, 'clip_model.joblib'))
        self.cfg = json.load(open(os.path.join(d, 'detector_config.json')))
        self.buffer_n = int(buffer_s * SR); self.update_n = int(update_every * SR); self.delay = confirm_delay
        self.reset()

    def reset(self):
        self.audio = np.zeros(0, np.float32); self.offset = 0          # samples dropped from the buffer's start
        self.win_t, self.win_p = [], []                                 # absolute window start (s), prob rows
        self.next_win = 0; self.since_update = 0
        self.events, self.counts = [], {'cough': 0, 'throat_clear': 0, 'episodes': 0}
        self._last_cough_end, self._run = -1e9, 0

    def _window_probs(self, starts):
        F = [features(self.audio[s - self.offset:s - self.offset + WIN]) for s in starts]
        return self.M['model'].predict_proba(pd.DataFrame(np.array(F), columns=NAMES)[self.M['columns']])

    def push(self, chunk):
        chunk = np.asarray(chunk, np.float32).ravel()
        self.audio = np.concatenate([self.audio, chunk]); self.since_update += len(chunk)
        total = self.offset + len(self.audio)
        starts = []
        while self.next_win + WIN <= total:
            starts.append(self.next_win); self.next_win += HOP
        probs = None
        if starts:
            P = self._window_probs(starts); self.win_t += [s / SR for s in starts]; self.win_p += list(P)
            probs = dict(zip(self.M['classes'], map(float, P[-1])))
        new = []
        if self.since_update >= self.update_n and len(self.win_t) > 5:
            self.since_update = 0; new = self._update()
        if len(self.audio) > self.buffer_n:                             # trim buffer and old windows
            drop = len(self.audio) - self.buffer_n
            self.audio = self.audio[drop:]; self.offset += drop
            keep = [i for i, t in enumerate(self.win_t) if t * SR >= self.offset]
            self.win_t = [self.win_t[i] for i in keep]; self.win_p = [self.win_p[i] for i in keep]
        tail = chunk[-HOP:] if len(chunk) else np.zeros(1)
        return dict(probs=probs, new_events=new, counts=dict(self.counts),
                    level_db=float(20 * np.log10(np.sqrt(np.mean(tail ** 2)) + 1e-9)), time_s=total / SR)

    def _update(self):
        t0 = self.offset / SR
        t = np.array(self.win_t) - t0; P = pd.DataFrame(np.array(self.win_p), columns=self.M['classes'])
        E = detect(self.audio, t, P, self.M, 'E4', self.cfg['E4'])
        now = (self.offset + len(self.audio)) / SR; new = []
        last = self.events[-1]['time_s'] if self.events else -1e9
        for _, e in E.iterrows():
            ts = t0 + e.peak_s
            if ts <= last + self.cfg['E4']['merge_s'] or now - ts < self.delay: continue   # already emitted / too fresh
            ev = dict(label=e.label, time_s=round(ts, 2), p=round(float(e.p), 2), end_s=round(t0 + e.end_s, 2))
            self.events.append(ev); new.append(ev); last = ts; self.counts[e.label] += 1
            if e.label == 'cough':                                      # episodes: >= 2 coughs, <= gap s apart
                if t0 + e.start_s - self._last_cough_end <= self.cfg['episode_gap_s']:
                    self._run += 1
                    if self._run == 2: self.counts['episodes'] += 1; ev['episode_started'] = True
                else: self._run = 1
                self._last_cough_end = t0 + e.end_s
        return new


if __name__ == '__main__':   # replay a file in 100 ms chunks and print confirmed events (no audio output)
    import librosa
    x, _ = librosa.load(sys.argv[1], sr=SR, mono=True); det = StreamingDetector()
    for i in range(0, len(x), HOP):
        u = det.push(x[i:i + HOP])
        for e in u['new_events']:
            print(f"{e['time_s']:7.2f}s  {e['label']:<13} p={e['p']:.2f}" + ('  <- episode' if e.get('episode_started') else ''))
    print('final counts:', det.counts)
