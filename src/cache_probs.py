"""Compute and cache sliding-window probabilities for every stream (the expensive part)."""
import sys, numpy as np, pandas as pd, joblib, time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from detector import window_probs
M = joblib.load('out/clip_model.joblib'); split = sys.argv[1]
X = np.load(f'cache/streams_{split}.npy').astype(np.float32) / 32767
info = pd.read_csv(f'cache/streams_{split}_info.csv'); out = {}
t0 = time.time()
for k, sid in enumerate(info.stream):
    t, P = window_probs(X[k], M); out[sid] = (t, P)
    if k == 0: print(f'first stream {time.time() - t0:.1f}s', flush=True)
joblib.dump(out, f'cache/probs_{split}.joblib'); print(split, 'done', round(time.time() - t0), 's')
