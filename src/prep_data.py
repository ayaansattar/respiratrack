"""Step 1: load A4 clips and ESC-50 background, make recording-grouped splits, save as one cache."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import wave, numpy as np, pandas as pd, sys
from scipy.signal import resample_poly
OUT = sys.argv[1] if len(sys.argv) > 1 else CACHE + 'data.npz'
SR = 16000; BAD_RECS = {129, 99}          # labels swapped / misaligned (A4 failure analysis)

def read_wav(p):
    w = wave.open(p); sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if w.getnchannels() > 1: x = x.reshape(-1, w.getnchannels()).mean(1)
    if sr != SR: x = resample_poly(x, SR, sr).astype(np.float32)
    return x

# ---- A4: 174 recordings -> 53 test / 31 val / 90 fit (grouped by recording) ----
m = pd.read_csv(f'{A4}/manifest.csv')
m['path'] = A4 + '/' + m.path.str.replace('data/', '', regex=False)
recs = np.array(sorted(m.recording.unique())); rng = np.random.default_rng(42); rng.shuffle(recs)
test_r, val_r, fit_r = set(recs[:53]), set(recs[53:84]), set(recs[84:])
m['split'] = m.recording.map(lambda r: 'test' if r in test_r else 'val' if r in val_r else 'fit')
m['bad'] = m.recording.isin(BAD_RECS)
m = m[~(m.bad & m.split.isin(['fit', 'val']))]            # drop bad recordings from training only
m['clip_idx'] = m.path.str.extract(r'_(\d)\.wav$')[0].astype(int)
a4 = dict(audio=np.stack([read_wav(p) for p in m.path]), meta=m.assign(source='a4').reset_index(drop=True))

# ---- ESC-50 background: every category except coughing; folds 1-3 fit, 4 val, 5 test ----
e = pd.read_csv(f'{ESC}/meta/esc50.csv'); e = e[e.category != 'coughing']
fold_split = {1: 'fit', 2: 'fit', 3: 'fit', 4: 'val', 5: 'test'}
bg_audio, bg_meta = [], []
for _, r in e.iterrows():
    x = read_wav(f'{ESC}/audio/{r.filename}')
    for k in range(5):                                     # five 1-s windows per 5-s clip
        bg_audio.append(x[k * SR:(k + 1) * SR])
        bg_meta.append(dict(path=r.filename, label='background', recording=f'esc_{r.src_file}', category=r.category,
                            split=fold_split[r.fold], win=k, source='esc50'))
bg = dict(audio=np.stack(bg_audio), meta=pd.DataFrame(bg_meta))
np.savez_compressed(OUT, a4_audio=a4['audio'], bg_audio=bg['audio'])
a4['meta'].to_csv(OUT.replace('.npz', '_a4.csv'), index=False); bg['meta'].to_csv(OUT.replace('.npz', '_bg.csv'), index=False)
print(a4['meta'].groupby(['split', 'label']).size().unstack())
print('A4 recordings per split:', a4['meta'].groupby('split').recording.nunique().to_dict(), ' bad recs in test:', sorted(set(a4['meta'][a4['meta'].bad].recording)))
print(bg['meta'].groupby('split').size().to_dict(), 'background windows')
