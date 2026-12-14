"""Step 7: turn the clip classifier into an event detector for continuous audio.

E2 naive : 1 s windows every 100 ms; each run of consecutive windows with the same top class
           (cough / throat clear) becomes one event.
E3       : E2 + energy gate (quiet windows are background) + per-class probability thresholds.
E4       : E3 + smoothed probabilities, respiratory regions split into separate bursts using the
           loudness envelope, each burst re-classified with its peak placed where the training
           clips had it (0.3 s), merging of near-duplicates, and cough episodes.
"""
import sys, numpy as np, pandas as pd
from scipy.signal import find_peaks
from joblib import Parallel, delayed
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *
from features import features, NAMES

SR, WIN, HOP = 16000, 16000, 1600
RESP = ('cough', 'throat_clear')


def frame_db(x, hop=160):
    n = len(x) // hop; f = x[:n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def window_probs(x, M, n_jobs=2):
    starts = np.arange(0, max(1, len(x) - WIN + 1), HOP)
    F = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(features)(x[s:s + WIN]) for s in starts)
    P = M['model'].predict_proba(pd.DataFrame(np.array(F), columns=NAMES)[M['columns']])
    return starts / SR, pd.DataFrame(P, columns=M['classes'])


def _localise(db, t0, t1, drop=20):
    """Peak, onset and end (s) of the loudest sound between t0 and t1."""
    a, b = int(t0 * 100), max(int(t0 * 100) + 1, min(len(db), int(t1 * 100)))
    pk = a + int(np.argmax(db[a:b])); on, en = pk, pk
    while on > 0 and db[on - 1] > db[pk] - drop and pk - on < 100: on -= 1
    while en < len(db) - 1 and db[en + 1] > db[pk] - drop and en - pk < 150: en += 1
    return pk / 100, on / 100, (en + 1) / 100


def _runs(labels):
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]: j += 1
        out.append((labels[i], i, j)); i = j + 1
    return out


def detect(x, t, P, M, mode, prm):
    db = frame_db(x); floor = np.percentile(db, 10)
    classes = list(P.columns); Pv = P.values
    win_max_db = np.array([db[int(s * 100):int(s * 100) + 100].max() for s in t])
    if mode == 'E4' and prm.get('smooth', 1) > 1:
        k = prm['smooth']; Pv = np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, mode='same'), 0, Pv)
    lab = np.array(classes)[Pv.argmax(1)]
    if mode in ('E3', 'E4'):
        quiet = win_max_db < floor + prm['gate_db']
        for c in RESP:
            ci = classes.index(c); lab[(lab == c) & (Pv[:, ci] < prm['thr'])] = 'background'
        lab[quiet] = 'background'
    events = []
    if mode in ('E2', 'E3'):
        for c, i, j in _runs(list(lab)):
            if c in RESP:
                pk, on, en = _localise(db, t[i], t[j] + 1.0)
                events.append(dict(label=c, start_s=on, end_s=en, peak_s=pk))
        return pd.DataFrame(events, columns=['label', 'start_s', 'end_s', 'peak_s'])
    # ---- E4: respiratory regions -> bursts -> aligned re-classification ----
    resp_mask = np.isin(lab, RESP)
    sm = np.convolve(db, np.ones(3) / 3, mode='same')
    for _, i, j in [r for r in _runs(list(resp_mask)) if r[0]]:
        a, b = int(t[i] * 100), min(len(db), int((t[j] + 1.0) * 100))
        pk_idx, _ = find_peaks(sm[a:b], prominence=prm['dip_db'], distance=max(1, int(prm['min_sep'] * 100)),
                               height=floor + prm['gate_db'])
        if len(pk_idx) == 0: pk_idx = [int(np.argmax(sm[a:b]))]
        for p in pk_idx:
            pk_t = (a + p) / 100
            s = int(np.clip(pk_t - 0.30, 0, (len(x) - WIN) / SR) * SR)
            pr = M['model'].predict_proba(pd.DataFrame([features(x[s:s + WIN])], columns=NAMES)[M['columns']])[0]
            pr = dict(zip(M['classes'], pr)); c = max(RESP, key=lambda k: pr[k])
            if pr['cough'] + pr['throat_clear'] < prm['thr2']: continue
            _, on, en = _localise(db, pk_t - 0.05, pk_t + 0.05)
            events.append(dict(label=c, start_s=on, end_s=en, peak_s=pk_t, p=pr[c]))
    E = pd.DataFrame(events, columns=['label', 'start_s', 'end_s', 'peak_s', 'p']).sort_values('peak_s')
    keep = []                                            # merge same-class events whose peaks are too close
    for _, r in E.iterrows():
        if keep and r.label == keep[-1]['label'] and r.peak_s - keep[-1]['peak_s'] < prm['merge_s']:
            if r.p > keep[-1]['p']: keep[-1] = r.to_dict()
            continue
        keep.append(r.to_dict())
    return pd.DataFrame(keep, columns=['label', 'start_s', 'end_s', 'peak_s', 'p'])


def episodes(E, gap=2.0):
    """Groups of >= 2 coughs with <= gap seconds between the end of one and the onset of the next."""
    c = E[E.label == 'cough'].sort_values('start_s'); out, cur, prev_end = [], [], -1e9
    for _, r in c.iterrows():
        if r.start_s - prev_end <= gap: cur.append(r)
        else:
            if len(cur) >= 2: out.append((cur[0].start_s, cur[-1].end_s, len(cur)))
            cur = [r]
        prev_end = r.end_s
    if len(cur) >= 2: out.append((cur[0].start_s, cur[-1].end_s, len(cur)))
    return pd.DataFrame(out, columns=['start_s', 'end_s', 'n_coughs'])
