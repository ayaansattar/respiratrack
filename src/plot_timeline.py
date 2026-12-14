"""Timeline figure for one stream: loudness, class probabilities, true events, E2 and E4 detections."""
import sys, json, numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from detector import detect, frame_db, episodes
split, sid, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open('out/detector_config.json')); M = joblib.load('out/clip_model.joblib')
info = pd.read_csv(f'cache/streams_{split}_info.csv'); k = list(info.stream).index(sid)
x = np.load(f'cache/streams_{split}.npy', mmap_mode='r')[k].astype(np.float32) / 32767
t, P = joblib.load(f'cache/probs_{split}.joblib')[sid]; T = pd.read_csv(f'cache/streams_{split}_truth.csv'); T = T[T.stream == sid]
E2 = detect(x, t, P, M, 'E2', {}); E4 = detect(x, t, P, M, 'E4', cfg['E4']); ep = episodes(E4, cfg['episode_gap_s'])
col = {'cough': '#D1495B', 'throat_clear': '#EDAE49', 'speech': '#00798C', 'background': '#9A9A9A'}
fig, ax = plt.subplots(3, 1, figsize=(13, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.3, 1.4]))
db = frame_db(x); ax[0].plot(np.arange(len(db)) / 100, db, lw=.6, color='0.35'); ax[0].set_ylabel('Loudness (dB)')
for _, r in T.iterrows():
    if r.kind in ('speech', 'transient'): ax[0].axvspan(r.start_s, r.end_s, color=col['speech'] if r.kind == 'speech' else '0.8', alpha=.12, lw=0)
for c in ['cough', 'throat_clear', 'speech']: ax[1].plot(t + 0.5, P[c], lw=1.1, color=col[c], label=c.replace('_', ' '))
ax[1].set_ylabel('Window\nprobability'); ax[1].set_ylim(-.02, 1.02); ax[1].legend(loc='upper right', ncol=3, frameon=False, fontsize=8)
rows = [('True events', T[T.kind == 'event']), ('E2 naive', E2), ('E4 final', E4)]
for y, (name, D) in enumerate(rows[::-1]):
    for _, r in D.iterrows(): ax[2].plot([r.start_s, max(r.end_s, r.start_s + .15)], [y, y], lw=7, color=col[r.label], solid_capstyle='butt')
for _, r in ep.iterrows(): ax[2].plot([r.start_s, r.end_s], [-.45, -.45], lw=2, color='k')
ax[2].set_yticks(range(3)); ax[2].set_yticklabels([n for n, _ in rows[::-1]]); ax[2].set_ylim(-.8, 2.6)
ax[2].set_xlabel('Time (s)'); ax[2].set_xlim(0, 60)
ax[2].text(0.2, -.7, 'black bar = detected cough episode', fontsize=7, color='0.3')
fig.suptitle(f'{sid}: shaded = speech; red = cough, yellow = throat clear', fontsize=10, x=.01, ha='left')
for a in ax: a.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(out, dpi=200)
print(len(T[T.kind == 'event']), 'true |', len(E2), 'E2 |', len(E4), 'E4 |', len(ep), 'episodes')
