"""Count-based evaluation of our own recordings (run after detect_file.py --both).

Truth: data/our_recordings/notes.csv with columns file, coughs, throat_clears, episodes (file = name without extension).
Writes results_our_recordings/counts.csv (per file, per model, per stage), counts_summary.csv,
and deck/real_results.json (the table on the results slide).
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import numpy as np, pandas as pd, soundfile as sf, librosa

RES = 'results_our_recordings'
notes = pd.read_csv('data/our_recordings/notes.csv'); notes['file'] = notes.file.astype(str).str.strip()
dur = {}
for f in glob.glob('data/our_recordings/*'):
    n, ext = os.path.splitext(os.path.basename(f))
    if ext.lower() in ('.wav', '.m4a', '.mp4', '.flac', '.mp3', '.aac'):
        try: dur[n] = sf.info(f).duration
        except Exception: dur[n] = librosa.get_duration(path=f)
rows = []
for model in ['A4+FluSense', 'A4-only']:
    for _, r in notes.iterrows():
        for mode in ['E2', 'E3', 'E4']:
            p = os.path.join(RES, model, f'{r.file}_{mode}.csv')
            if not os.path.exists(p): continue
            E = pd.read_csv(p); ep = pd.read_csv(os.path.join(RES, model, f'{r.file}_episodes.csv'))
            rows.append(dict(model=model, stage=mode, file=r.file, minutes=dur.get(r.file, np.nan) / 60,
                             true_coughs=r.coughs, det_coughs=int((E.label == 'cough').sum()),
                             true_throat_clears=r.throat_clears, det_throat_clears=int((E.label == 'throat_clear').sum()),
                             true_episodes=r.episodes, det_episodes=len(ep) if mode == 'E4' else np.nan))
D = pd.DataFrame(rows); D.to_csv(os.path.join(RES, 'counts.csv'), index=False)
D['err_c'] = (D.det_coughs - D.true_coughs).abs(); D['err_t'] = (D.det_throat_clears - D.true_throat_clears).abs()
neg = D.true_coughs + D.true_throat_clears == 0
S = D.groupby(['model', 'stage']).agg(cough_count_MAE=('err_c', 'mean'), throat_clear_count_MAE=('err_t', 'mean'),
                                      total_true=('true_coughs', lambda s: int(s.sum() + D.loc[s.index, 'true_throat_clears'].sum())),
                                      total_detected=('det_coughs', lambda s: int(s.sum() + D.loc[s.index, 'det_throat_clears'].sum()))).round(2)
fa = D[neg].groupby(['model', 'stage']).apply(lambda g: (g.det_coughs + g.det_throat_clears).sum() / g.minutes.sum(), include_groups=False)
S['false_alarms_per_min_in_negatives'] = fa.round(2); S.to_csv(os.path.join(RES, 'counts_summary.csv')); print(S.to_string())

# slide table: final model, E2 vs E4 per file
P = D[D.model == 'A4+FluSense']
hdr = lambda t: {'text': t, 'options': {'bold': True, 'color': 'FFFFFF', 'fill': {'color': '17263D'}}}
table = [[hdr('Recording'), hdr('Performed (cough / throat clear)'), hdr('E2 naive'), hdr('E4 final')]]
for f in notes.file:
    g = P[P.file == f].set_index('stage')
    if g.empty: continue
    t = g.iloc[0]
    table.append([f, f'{t.true_coughs} / {t.true_throat_clears}' + (f'  ({int(t.true_episodes)} ep.)' if t.true_episodes else ''),
                  f"{g.loc['E2', 'det_coughs']} / {g.loc['E2', 'det_throat_clears']}",
                  f"{g.loc['E4', 'det_coughs']} / {g.loc['E4', 'det_throat_clears']}" + (f"  ({int(g.loc['E4', 'det_episodes'])} ep.)" if t.true_episodes else '')])
s2, s4 = S.loc[('A4+FluSense', 'E2')], S.loc[('A4+FluSense', 'E4')]
cap = (f"Final model. Count error per file (coughs): E2 {s2.cough_count_MAE:.1f}, E4 {s4.cough_count_MAE:.1f}; "
       f"(throat clears): E2 {s2.throat_clear_count_MAE:.1f}, E4 {s4.throat_clear_count_MAE:.1f}. "
       f"False alarms in the no-event file: E2 {s2.false_alarms_per_min_in_negatives:.1f}/min, E4 {s4.false_alarms_per_min_in_negatives:.1f}/min.")
json.dump(dict(table=table, caption=cap), open('deck/real_results.json', 'w'), indent=1); print(cap)
