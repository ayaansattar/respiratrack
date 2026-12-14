"""Run the FROZEN detector configs once on the synthetic TEST streams (preview before real recordings)."""
import sys, json, pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from run_detector import run; from evaluate import summarise
cfg = json.load(open('out/detector_config.json')); rows, per = [], []
for mode in ['E2', 'E3', 'E4']:
    S = run('test', mode, cfg[mode]); rows.append(dict(mode=mode, **summarise(S, len(S))))
    for sc, G in S.groupby('scenario'):
        per.append(dict(mode=mode, scenario=sc, f1=round(2 * G.tp.sum() / max(1, G.n_pred.sum() + G.n_true.sum()), 3),
                        recall=round(G.tp.sum() / G.n_true.sum(), 3) if G.n_true.sum() else None, false_alarms=int(G.fa.sum()), duplicates=int(G.dup.sum())))
R = pd.DataFrame(rows); P = pd.DataFrame(per)
R.to_csv('out/synthetic_test_results.csv', index=False); P.to_csv('out/synthetic_test_by_scenario.csv', index=False)
print(R.to_string(index=False)); print(P.pivot(index='scenario', columns='mode', values=['f1', 'false_alarms']).to_string())
