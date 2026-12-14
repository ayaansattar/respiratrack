"""Features for the FluSense windows. fit: clean + 1 augmented copy; val: clean + 1 augmented; test: clean only.
Noise for augmentation comes from the matching ESC-50 folds, as for A4."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *
from features import features, NAMES
from augment import augment, rms
C = CACHE
W = np.load(C + 'flusense_windows.npy'); M = pd.read_csv(C + 'flusense_windows.csv')
B = np.load(C + 'data.npz')['bg_audio']; mb = pd.read_csv(C + 'data_bg.csv')
aud_ok = np.array([rms(b) for b in B]) > 1e-3; rng = np.random.default_rng(3)
aud, meta = [], []
for i, r in M.iterrows():
    base = dict(split=r.split, label=r.label, group=f'fs_{r.file}', source='flusense', category=r.category)
    aud.append(W[i]); meta.append({**base, 'variant': 'clean'})
    if r.split in ('fit', 'val'):
        pool = B[(mb.split == r.split).values & aud_ok]
        aud.append(augment(W[i], pool, rng, shift=r.label != 'background')); meta.append({**base, 'variant': 'aug'})
F = Parallel(n_jobs=2, batch_size=64)(delayed(features)(a) for a in aud)
df = pd.concat([pd.DataFrame(meta), pd.DataFrame(np.array(F), columns=NAMES)], axis=1); df.to_pickle(C + 'features_fs.pkl')
print(df.groupby(['split', 'label']).size().unstack(fill_value=0))
