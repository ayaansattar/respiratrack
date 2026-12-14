"""Cut the FluSense subset into 1 s windows that look like the training clips.

cough / throat clear : one window per loud burst inside each labelled segment (up to 3), burst peak at 0.3 s
speech               : up to 2 windows lying fully inside each speech segment
background           : sneeze, sniffle, gasp, breathe, hiccup... (short events: peak at 0.3 s) and
                       'etc' / silence segments (up to 2 windows each); never overlapping a cough/throat clear
Split by clip (seed 7): 70% fit, 15% val, 15% test.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import find_peaks
C = CACHE; SR = 16000
m = pd.read_csv(FS + 'metadata.csv')
m['label'] = m.label.replace({'throat-clearing': 'throat_clear'})
files = np.array(sorted(m.filename.unique())); rng = np.random.default_rng(7); rng.shuffle(files)
n = len(files); split = {f: ('fit' if i < .7 * n else 'val' if i < .85 * n else 'test') for i, f in enumerate(files)}
RESP = {'cough', 'throat_clear'}; SHORT_BG = {'sneeze', 'sniffle', 'gasp', 'breathe', 'hiccup', 'wheeze', 'snore', 'vomit'}

def db_env(x):
    k = len(x) // 160; return 20 * np.log10(np.sqrt((x[:k * 160].reshape(k, 160) ** 2).mean(1)) + 1e-9)

W, rows = [], []
for f in files:
    x, sr = sf.read(FS + 'audio/' + f, dtype='float32'); assert sr == SR
    if len(x) < SR: continue
    L = m[m.filename == f]; db = db_env(x); dur = len(x) / SR
    resp_iv = L[L.label.isin(RESP)][['start', 'end']].values
    def clear_of_resp(a, b): return not any((a < e + 0.1) and (s - 0.1 < b) for s, e in resp_iv)
    def take(a, label, cat, seg):
        a = float(np.clip(a, 0, dur - 1.0)); s = int(a * SR)
        W.append(x[s:s + SR]); rows.append(dict(label=label, category=cat, file=f, split=split[f], t0=round(a, 2), seg=seg))
    for si, r in L.iterrows():
        a, b = int(r.start * 100), max(int(r.start * 100) + 1, int(r.end * 100))
        if r.label in RESP or r.label in SHORT_BG:
            seg = db[a:b]
            pk, pr = find_peaks(seg, prominence=6, distance=25)
            pk = pk[np.argsort(-seg[pk])][:3] if len(pk) else [int(np.argmax(seg))]
            for p in pk:
                t = (a + p) / 100 - 0.30
                if r.label in RESP or clear_of_resp(t, t + 1): take(t, r.label if r.label in RESP else 'background', r.label, si)
        elif r.end - r.start >= 1.0:
            for t in rng.uniform(r.start, r.end - 1.0, size=2 if r.end - r.start > 2 else 1):
                lab = 'speech' if r.label == 'speech' else 'background'
                if clear_of_resp(t, t + 1): take(t, lab, r.label, si)
M = pd.DataFrame(rows); np.save(C + 'flusense_windows.npy', np.stack(W).astype(np.float32)); M.to_csv(C + 'flusense_windows.csv', index=False)
print(M.groupby(['split', 'label']).size().unstack(fill_value=0)); print(M[M.label == 'background'].category.value_counts().to_dict())
pd.Series(split).rename('split').to_csv(C + 'flusense_file_split.csv')
