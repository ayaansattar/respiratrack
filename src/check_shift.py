"""Accuracy of the final clip model on clean A4 test clips as the event moves through the window.
A4 events peak at ~0.30 s; offset o puts the peak at ~0.30+o s. Peaks outside 0-1 s mean the event is cut off."""
import sys, numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from features import features
d = np.load('cache/data.npz'); A = d['a4_audio']; ma = pd.read_csv('cache/data_a4.csv')
M = joblib.load('out/clip_model.joblib'); te = ma[(ma.split == 'test') & (ma.label != 'speech')]
def shifted(x, o):
    s = int(o * 16000); y = np.zeros_like(x) + np.random.default_rng(0).normal(0, 1e-4, len(x)).astype(np.float32)
    if s >= 0: y[s:] = x[:len(x) - s]
    else: y[:s] = x[-s:]
    return y
rows = []
for o in [-0.4, -0.3, -0.2, -0.1, 0.0, 0.2, 0.4, 0.55, 0.65, 0.75]:
    F = np.array(Parallel(n_jobs=2)(delayed(features)(shifted(A[i], o)) for i in te.index))
    p = M['model'].predict(pd.DataFrame(F, columns=__import__('features').NAMES)[M['columns']])
    rows.append(dict(peak_at_s=round(0.30 + o, 2), correct=np.mean(p == te.label.values).round(3),
                     called_background=np.mean(p == 'background').round(3), cough_as_tc=np.mean((te.label.values == 'cough') & (p == 'throat_clear')).round(3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('out/shift_check.csv', index=False)
