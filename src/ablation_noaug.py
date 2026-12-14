"""Ablation: same model trained on clean (unshifted, noise-free) A4 fit clips + the same background windows."""
import sys, numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from features import features, NAMES
from sklearn.ensemble import HistGradientBoostingClassifier
d = np.load('cache/data.npz'); A = d['a4_audio']; ma = pd.read_csv('cache/data_a4.csv')
df = pd.read_pickle('cache/features.pkl'); M = joblib.load('out/clip_model.joblib'); cols = M['columns']
fitc = ma[ma.split.isin(['fit', 'val'])]
Fc = pd.DataFrame(np.array(Parallel(n_jobs=2)(delayed(features)(A[i]) for i in fitc.index)), columns=NAMES).assign(label=fitc.label.values)
bg = df[df.split.isin(['fit', 'val']) & (df.label == 'background')].sample(len(fitc) // 3 * 1, random_state=0)
tr = pd.concat([Fc, bg[NAMES + ['label']]])
m0 = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=400, random_state=0).fit(tr[cols], tr.label)
te = df[df.split == 'test']
for name, part in [('clean A4 test', te[(te.source == 'a4') & (te.variant == 'clean')]), ('shifted+noisy A4 test', te[(te.source == 'a4') & (te.variant == 'aug')]), ('ESC-50 background', te[te.source == 'esc50'])]:
    print(f'{name:24s} no-aug={np.mean(m0.predict(part[cols]) == part.label):.3f}  with-aug={np.mean(M["model"].predict(part[cols]) == part.label):.3f}')
tcl = ma[(ma.split == 'test') & (ma.label != 'speech')]
def shifted(x, o):
    s = int(o * 16000); y = np.zeros_like(x) + np.random.default_rng(0).normal(0, 1e-4, len(x)).astype(np.float32)
    if s >= 0: y[s:] = x[:len(x) - s]
    else: y[:s] = x[-s:]
    return y
for o in [-0.2, 0.0, 0.4, 0.55]:
    F = pd.DataFrame(np.array(Parallel(n_jobs=2)(delayed(features)(shifted(A[i], o)) for i in tcl.index)), columns=NAMES)
    print(f'peak at {0.3 + o:.2f}s  no-aug={np.mean(m0.predict(F[cols]) == tcl.label.values):.3f}  with-aug={np.mean(M["model"].predict(F[cols]) == tcl.label.values):.3f}')
