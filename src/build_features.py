"""Step 2: build augmented feature tables for fit / val / test.

fit : each A4 clip x4 augmented copies + background windows (augmented gain/mix), noise from ESC-50 folds 1-3
val : each A4 clip clean + x2 augmented, noise from ESC-50 fold 4 (used for model selection)
test: A4 held-out clips clean (E1, comparable to the A4 report) and x2 shifted+noisy, noise from fold 5;
      ESC-50 fold 5 windows as background
"""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *
from features import features, NAMES
from augment import augment, rms

C = CACHE
d = np.load(C + 'data.npz'); A = d['a4_audio']; B = d['bg_audio']
ma = pd.read_csv(C + 'data_a4.csv'); mb = pd.read_csv(C + 'data_bg.csv')
rng = np.random.default_rng(0)
bg_level = np.array([rms(b) for b in B])
audible = bg_level > 1e-3                         # ESC-50 pads clips with digital silence

def noise_pool(split):
    return B[(mb.split == split).values & audible]

rows, X = [], []
def add(audio_list, meta):
    feats = Parallel(n_jobs=2, batch_size=64)(delayed(features)(a) for a in audio_list)
    X.extend(feats); rows.extend(meta)

for split, n_aug, keep_clean, pool in [('fit', 4, False, 'fit'), ('val', 2, True, 'val'), ('test', 2, True, 'test')]:
    P = noise_pool(pool); aud, meta = [], []
    for i, r in ma[ma.split == split].iterrows():
        base = dict(split=split, label=r.label, group=f'a4_{r.recording}', source='a4', clip_idx=r.clip_idx)
        if keep_clean: aud.append(A[i]); meta.append({**base, 'variant': 'clean'})
        for k in range(n_aug):
            aud.append(augment(A[i], P, rng)); meta.append({**base, 'variant': 'aug'})
    # background: audible windows (plus some near-silent ones with a noise floor), sized ~1.3x one A4 class
    idx = np.where((mb.split == split).values)[0]
    n_bg = int(1.3 * (ma.split == split).sum() / 3 * (n_aug + keep_clean))
    loud = idx[audible[idx]]; quiet = idx[~audible[idx]]
    pick = np.r_[rng.choice(loud, int(n_bg * 0.85), replace=False), rng.choice(quiet, int(n_bg * 0.15), replace=False)]
    for j in pick:
        x = B[j] if audible[j] else B[j] + rng.normal(0, 10 ** (rng.uniform(-70, -50) / 20), len(B[j])).astype(np.float32)
        if split == 'fit' and rng.random() < 0.5:
            x = augment(x, P, rng, shift=False, snr_choices=(None, 10, 0))
        aud.append(x.astype(np.float32))
        meta.append(dict(split=split, label='background', group=mb.recording[j], source='esc50',
                         category=mb.category[j], variant='clean'))
    add(aud, meta); print(split, len(aud), flush=True)

df = pd.concat([pd.DataFrame(rows), pd.DataFrame(np.array(X), columns=NAMES)], axis=1)
df.to_pickle(C + 'features.pkl')
print(df.groupby(['split', 'label', 'variant']).size().unstack(fill_value=0))
