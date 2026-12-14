"""Retrain with A4 + ESC-50 + FluSense. Class-balanced sample weights (throat clears are scarce in FluSense).
Select on val (all sources), refit on fit+val, evaluate once on test; compare with the A4-only model."""
import sys, json, time, numpy as np, pandas as pd, joblib
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *
from features import NAMES
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
C, O = 'cache/', 'out/'
df = pd.concat([pd.read_pickle(C + 'features.pkl'), pd.read_pickle(C + 'features_fs.pkl')], ignore_index=True)
ONSET = ['rise_time', 'attack_share', 'max_rise_slope']; cols = [n for n in NAMES if n not in ONSET]
fit, val, test = (df[df.split == s] for s in ('fit', 'val', 'test'))
CANDS = {f'HGB lr={lr} depth={d}': (lambda lr=lr, d=d: HistGradientBoostingClassifier(learning_rate=lr, max_iter=500, max_depth=d, random_state=0))
         for lr in (0.05, 0.1) for d in (None, 8)}
CANDS.update({f'RF 400 max_features={mf}': (lambda mf=mf: RandomForestClassifier(400, max_features=mf, n_jobs=2, random_state=0)) for mf in (0.3, 'sqrt')})
CANDS.update({f'SVM C={c} gamma=0.003': (lambda c=c: make_pipeline(StandardScaler(), SVC(C=c, gamma=0.003, probability=True, random_state=0))) for c in (10, 30)})
def fitw(m, D):
    w = compute_sample_weight('balanced', D.label)
    if hasattr(m, 'steps'): return m.fit(D[cols], D.label, svc__sample_weight=w)
    return m.fit(D[cols], D.label, sample_weight=w)
res = []
for name, make in CANDS.items():
    t = time.time(); m = fitw(make(), fit); p = m.predict(val[cols])
    res.append(dict(model=name, val_macro_f1=round(f1_score(val.label, p, average='macro'), 4),
                    val_tc_f1=round(f1_score(val.label, p, labels=['throat_clear'], average='macro'), 4), secs=round(time.time() - t)))
    print(res[-1], flush=True)
R = pd.DataFrame(res).sort_values('val_macro_f1', ascending=False); R.to_csv(O + 'model_selection_fs.csv', index=False)
best = R.iloc[0].model; print('BEST', best)
final = fitw(CANDS[best](), pd.concat([fit, val]))
joblib.dump(dict(model=final, columns=cols, classes=list(final.classes_)), O + 'clip_model.joblib')
old = joblib.load('out_a4only/clip_model.joblib')
parts = [('A4 test, clean (E1)', test[(test.source == 'a4') & (test.variant == 'clean')]),
         ('A4 test, shifted + noisy', test[(test.source == 'a4') & (test.variant == 'aug')]),
         ('ESC-50 background', test[test.source == 'esc50']),
         ('FluSense test windows', test[test.source == 'flusense'])]
out = []
for name, P in parts:
    po, pn = old['model'].predict(P[old['columns']]), final.predict(P[cols])
    row = dict(test=name, n=len(P), acc_A4only=round(accuracy_score(P.label, po), 3), acc_with_FluSense=round(accuracy_score(P.label, pn), 3))
    for c in ['cough', 'throat_clear', 'speech', 'background']:
        if (P.label == c).any(): row[f'recall_{c}'] = f"{np.mean(po[P.label == c] == c):.2f} -> {np.mean(pn[P.label == c] == c):.2f}"
    out.append(row)
T = pd.DataFrame(out); T.to_csv(O + 'e1_results_fs.csv', index=False); print(T.to_string(index=False))
P = test[test.source == 'flusense']; pn = final.predict(P[cols]); labs = ['cough', 'throat_clear', 'speech', 'background']
print('\nFluSense test confusion (with FluSense):\n', pd.DataFrame(confusion_matrix(P.label, pn, labels=labs), index=labs, columns=labs))
bg = P[P.label == 'background'].assign(pred=pn[(P.label == 'background').values])
print('FluSense background categories called respiratory:', bg[bg.pred.isin(['cough', 'throat_clear'])].category.value_counts().to_dict())
