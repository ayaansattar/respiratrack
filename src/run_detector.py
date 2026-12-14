"""Run E2/E3/E4 on a split of synthetic streams with given parameters; return per-stream scores."""
import sys, json, numpy as np, pandas as pd, joblib
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *
from detector import detect, episodes
from evaluate import score_stream, true_episodes, summarise
M = joblib.load('out/clip_model.joblib')

def run(split, mode, prm, return_events=False, model=None, probs_suffix=''):
    MM = model or M
    X = np.load(f'cache/streams_{split}.npy', mmap_mode='r'); probs = joblib.load(f'cache/probs_{split}{probs_suffix}.joblib')
    T = pd.read_csv(f'cache/streams_{split}_truth.csv'); info = pd.read_csv(f'cache/streams_{split}_info.csv')
    rows, evs = [], {}
    for k, sid in enumerate(info.stream):
        x = X[k].astype(np.float32) / 32767; t, P = probs[sid]; tr = T[T.stream == sid]
        E = detect(x, t, P, MM, mode, prm); evs[sid] = E
        rows.append(dict(stream=sid, scenario=info.scenario[k], **score_stream(E, tr, episodes(E, prm.get('ep_gap', 2.0)), true_episodes(tr))))
    S = pd.DataFrame(rows)
    return (S, evs) if return_events else S

if __name__ == '__main__':
    split = sys.argv[1]; prm = json.loads(sys.argv[2]) if len(sys.argv) > 2 else dict(gate_db=10, thr=0.5, smooth=3, dip_db=6, min_sep=0.2, thr2=0.5, merge_s=0.2)
    for mode in ['E2', 'E3', 'E4']:
        S = run(split, mode, prm); print(mode, summarise(S, len(S)))
        print('   per scenario F1:', S.groupby('scenario').apply(lambda g: round(2 * g.tp.sum() / max(1, g.n_pred.sum() + g.n_true.sum()), 3), include_groups=False).to_dict(),
              ' FA in S5:', int(S[S.scenario == 'S5'].fa.sum()))
