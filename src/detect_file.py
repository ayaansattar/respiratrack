"""Step 10: run the FROZEN detector on real recordings, and score them if Audacity labels exist.

Usage:
    python src/detect_file.py OUT_DIR rec1.wav [rec2.m4a ...]
    python src/detect_file.py --both OUT_DIR rec1.wav ...   # also run the A4-only model (ablation) from out_a4only/
The primary model (A4 + FluSense) and its settings were chosen on validation data before any real recording was seen.
For each recording it writes OUT_DIR/<name>_E2.csv, _E3.csv, _E4.csv, _episodes.csv and a timeline PNG.
If a label file <name>_labels.txt (Audacity "Export Labels": start, end, label per line) sits next to the
audio, it also scores E2/E3/E4 and writes OUT_DIR/results.csv. Labels other than cough / throat_clear
(for example 'unsure') are ignored when scoring.
"""
import sys, os, json, numpy as np, pandas as pd, joblib, librosa
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from detector import window_probs, detect, episodes, frame_db
from evaluate import score_stream, summarise

def load(d): return joblib.load(os.path.join(ROOT, d, 'clip_model.joblib')), json.load(open(os.path.join(ROOT, d, 'detector_config.json')))
col = {'cough': '#D1495B', 'throat_clear': '#EDAE49', 'speech': '#00798C'}


def read_labels(p):
    L = pd.read_csv(p, sep='\t', header=None, names=['start_s', 'end_s', 'label'], comment='\\')
    L['label'] = L.label.str.strip().str.lower().str.replace(' ', '_').str.replace('-', '_')
    L = L[L.label.isin(['cough', 'throat_clear'])].copy(); L['kind'] = 'event'
    return L


def truth_episodes(L, gap):
    c = L[L.label == 'cough'].sort_values('start_s'); out, cur, prev = [], [], -1e9
    for _, r in c.iterrows():
        if r.start_s - prev <= gap: cur.append(r)
        else:
            if len(cur) >= 2: out.append((cur[0].start_s, cur[-1].end_s))
            cur = [r]
        prev = r.end_s
    if len(cur) >= 2: out.append((cur[0].start_s, cur[-1].end_s))
    return pd.DataFrame(out, columns=['start_s', 'end_s'])


def plot(name, x, t, P, L, D, ep, path):
    fig, ax = plt.subplots(3, 1, figsize=(13, 6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.2, 1.3]))
    db = frame_db(x); ax[0].plot(np.arange(len(db)) / 100, db, lw=.6, color='0.35'); ax[0].set_ylabel('Loudness (dB)')
    for c in ['cough', 'throat_clear', 'speech']: ax[1].plot(t + .5, P[c], lw=1, color=col[c], label=c.replace('_', ' '))
    ax[1].legend(loc='upper right', ncol=3, frameon=False, fontsize=8); ax[1].set_ylabel('Probability')
    rows = ([('Labels', L)] if L is not None else []) + [(m, D[m]) for m in ['E2', 'E4']]
    for y, (n, E) in enumerate(rows[::-1]):
        for _, r in E.iterrows(): ax[2].plot([r.start_s, max(r.end_s, r.start_s + .15)], [y, y], lw=7, color=col[r.label], solid_capstyle='butt')
    for _, r in ep.iterrows(): ax[2].plot([r.start_s, r.end_s], [-.45, -.45], lw=2, color='k')
    ax[2].set_yticks(range(len(rows))); ax[2].set_yticklabels([n for n, _ in rows[::-1]]); ax[2].set_ylim(-.8, len(rows) - .4)
    ax[2].set_xlabel('Time (s)'); fig.suptitle(f'{name}: red = cough, yellow = throat clear, black = cough episode', fontsize=10, x=.01, ha='left')
    for a in ax: a.spines[['top', 'right']].set_visible(False)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


if __name__ == '__main__':
    args = sys.argv[1:]; both = '--both' in args; args = [a for a in args if a != '--both']
    out_root, files, scores = args[0], args[1:], []
    MODELS = [('A4+FluSense', 'out')] + ([('A4-only', 'out_a4only')] if both else [])
    for mname, mdir in MODELS:
        M, cfg = load(mdir)
        out = os.path.join(out_root, mname) if both else out_root; os.makedirs(out, exist_ok=True)
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            x, _ = librosa.load(f, sr=16000, mono=True)
            t, P = window_probs(x.astype(np.float32), M)
            D = {m: detect(x, t, P, M, m, cfg[m]) for m in ['E2', 'E3', 'E4']}
            for m, E in D.items(): E.to_csv(os.path.join(out, f'{name}_{m}.csv'), index=False)
            ep = episodes(D['E4'], cfg['episode_gap_s']); ep.to_csv(os.path.join(out, f'{name}_episodes.csv'), index=False)
            lp = os.path.join(os.path.dirname(f), f'{name}_labels.txt'); L = read_labels(lp) if os.path.exists(lp) else None
            plot(name, x, t, P, L, D, ep, os.path.join(out, f'{name}_timeline.png'))
            msg = f'[{mname}] {name}: ' + ', '.join(f'{m} {len(E)} events' for m, E in D.items()) + f', {len(ep)} episodes'
            if L is not None:
                te = truth_episodes(L, cfg['episode_gap_s'])
                for m, E in D.items():
                    scores.append(dict(model=mname, file=name, mode=m, minutes=len(x) / 16000 / 60,
                                       **score_stream(E, L, episodes(E, cfg['episode_gap_s']), te)))
                msg += f' | labelled: {len(L)} events'
            print(msg, flush=True)
    if scores:
        S = pd.DataFrame(scores); S.to_csv(os.path.join(out_root, 'results_per_file.csv'), index=False)
        R = pd.DataFrame([dict(model=k[0], mode=k[1], **summarise(G, G.minutes.sum())) for k, G in S.groupby(['model', 'mode'])])
        R.to_csv(os.path.join(out_root, 'results.csv'), index=False); print(R.to_string(index=False))
