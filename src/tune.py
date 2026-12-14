"""Step 8: tune E3 and E4 settings on the VAL streams only; pick by event F1; save the frozen config."""
import sys, json, itertools, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from run_detector import run
from evaluate import summarise

def ev(mode, prm):
    S = run('val', mode, prm); r = summarise(S, len(S)); return dict(mode=mode, **prm, **r)

e3 = [dict(gate_db=g, thr=t) for g, t in itertools.product([6, 10, 15, 20], [0.5, 0.7, 0.85, 0.95])]
rng = np.random.default_rng(0)
space = dict(gate_db=[6, 10, 15, 20], thr=[0.5, 0.7, 0.85], smooth=[1, 3, 5], dip_db=[6, 9, 12], min_sep=[0.2, 0.3, 0.4],
             thr2=[0.5, 0.7, 0.9], merge_s=[0.2, 0.4])
e4 = [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(70)]
e4 = [dict(t) for t in {tuple(sorted(d.items())) for d in e4}]
R = Parallel(n_jobs=2)(delayed(ev)(m, p) for m, P in [('E3', e3), ('E4', e4)] for p in P)
R = pd.DataFrame(R); R.to_csv('out/tuning_val.csv', index=False)
for m in ['E3', 'E4']:
    print(R[R['mode'] == m].sort_values('f1', ascending=False).head(5).drop(columns=['mode']).to_string(index=False))
best = {m: R[R['mode'] == m].sort_values(['f1', 'fa_per_min'], ascending=[False, True]).iloc[0] for m in ['E3', 'E4']}
keys = {'E3': ['gate_db', 'thr'], 'E4': list(space)}
cfg = {m: {k: (float(best[m][k]) if not float(best[m][k]).is_integer() else int(best[m][k])) for k in keys[m]} for m in best}
cfg['E2'] = {}; cfg['episode_gap_s'] = 2.0; cfg['onset_tolerance_s'] = 0.5
json.dump(cfg, open('out/detector_config.json', 'w'), indent=2); print(json.dumps(cfg, indent=2))
