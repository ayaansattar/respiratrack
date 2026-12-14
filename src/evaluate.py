"""Event and episode scoring.

Events: one-to-one matching of predicted to true events of the same class, onsets within TOL seconds
(closest pairs first). An unmatched prediction within 1 s of an already-matched true event of the same
class counts as a duplicate; other unmatched predictions are false alarms.
Episodes: a predicted episode matches a true one if their time spans overlap (one-to-one).
"""
import numpy as np, pandas as pd
TOL = 0.5


def match(pred, truth, tol=TOL):
    pairs = []
    for i, p in pred.iterrows():
        for j, g in truth.iterrows():
            d = abs(p.start_s - g.start_s)
            if p.label == g.label and d <= tol: pairs.append((d, i, j))
    used_p, used_t, m = set(), set(), []
    for d, i, j in sorted(pairs):
        if i not in used_p and j not in used_t: used_p.add(i); used_t.add(j); m.append((i, j, d))
    return m


def score_stream(pred, truth, pred_ep, true_ep):
    truth = truth[truth.kind == 'event'].reset_index(drop=True); pred = pred.reset_index(drop=True)
    m = match(pred, truth); mp = {i for i, _, _ in m}; mt = {j for _, j, _ in m}
    dup = fa = 0
    for i, p in pred.iterrows():
        if i in mp: continue
        near = truth.loc[[j for j in mt if truth.label[j] == p.label]]
        if len(near) and (np.abs(near.start_s - p.start_s) <= 1.0).any(): dup += 1
        else: fa += 1
    out = dict(tp=len(m), n_pred=len(pred), n_true=len(truth), dup=dup, fa=fa,
               onset_err=np.mean([d for _, _, d in m]) if m else np.nan)
    for c in ('cough', 'throat_clear'):
        out[f'tp_{c}'] = sum(truth.label[j] == c for _, j, _ in m)
        out[f'pred_{c}'] = int((pred.label == c).sum()) if len(pred) else 0
        out[f'true_{c}'] = int((truth.label == c).sum())
    # episodes
    used, ep_tp = set(), 0
    for _, p in pred_ep.iterrows():
        for k, g in true_ep.iterrows():
            if k not in used and p.start_s <= g.end_s and g.start_s <= p.end_s: used.add(k); ep_tp += 1; break
    out.update(ep_tp=ep_tp, ep_pred=len(pred_ep), ep_true=len(true_ep))
    return out


def true_episodes(T):
    e = T[T.episode.notna()]
    return e.groupby('episode').agg(start_s=('start_s', 'min'), end_s=('end_s', 'max')).reset_index(drop=True)


def summarise(S, minutes):
    tot = S.sum(numeric_only=True)
    f1 = lambda tp, np_, nt: 2 * tp / (np_ + nt) if np_ + nt else np.nan
    r = dict(precision=tot.tp / tot.n_pred if tot.n_pred else np.nan, recall=tot.tp / tot.n_true if tot.n_true else np.nan,
             f1=f1(tot.tp, tot.n_pred, tot.n_true),
             cough_f1=f1(tot.tp_cough, tot.pred_cough, tot.true_cough),
             throat_clear_f1=f1(tot.tp_throat_clear, tot.pred_throat_clear, tot.true_throat_clear),
             duplicates=int(tot.dup), false_alarms=int(tot.fa), fa_per_min=tot.fa / minutes,
             count_mae=np.mean(np.abs(S.n_pred - S.n_true)), onset_err_s=S.onset_err.mean(),
             episode_recall=tot.ep_tp / tot.ep_true if tot.ep_true else np.nan,
             episode_precision=tot.ep_tp / tot.ep_pred if tot.ep_pred else np.nan)
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
