"""Step 3: model selection on val (grouped by recording), refit on fit+val, evaluate on test (E1).

Selection metric: macro F1 over the 4 classes on the val set (clean + augmented A4, ESC-50 fold 4).
Two feature sets are compared so the effect of the new onset features is visible:
  'a4'    : A4 features without absolute peak time (57)
  'a4+on' : plus rise time, attack share, max rise slope (60)
"""
import sys, json, itertools, numpy as np, pandas as pd, joblib
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *
from features import NAMES
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

C = CACHE; O = OUT
df = pd.read_pickle(C + 'features.pkl')
CLASSES = ['cough', 'throat_clear', 'speech', 'background']
ONSET = ['rise_time', 'attack_share', 'max_rise_slope']
FSETS = {'a4': [n for n in NAMES if n not in ONSET], 'a4+on': NAMES}
fit, val, test = (df[df.split == s] for s in ('fit', 'val', 'test'))

def models():
    for Cc, g in itertools.product([3, 10, 30, 100], [0.003, 0.01, 0.03]):
        yield f'SVM C={Cc} gamma={g}', lambda Cc=Cc, g=g: make_pipeline(StandardScaler(), SVC(C=Cc, gamma=g, probability=True, random_state=0))
    for mf in [0.3, 'sqrt']:
        yield f'RF 400 max_features={mf}', lambda mf=mf: RandomForestClassifier(400, max_features=mf, n_jobs=2, random_state=0)
    for lr in [0.05, 0.1]:
        yield f'HGB lr={lr}', lambda lr=lr: HistGradientBoostingClassifier(learning_rate=lr, max_iter=400, random_state=0)

res = []
for fs, cols in FSETS.items():
    for name, make in models():
        m = make().fit(fit[cols], fit.label)
        p = m.predict(val[cols])
        res.append(dict(features=fs, model=name, val_macro_f1=f1_score(val.label, p, average='macro'),
                        val_acc=accuracy_score(val.label, p),
                        val_cough_f1=f1_score(val.label, p, labels=['cough'], average='macro')))
        print(res[-1], flush=True)
R = pd.DataFrame(res).sort_values('val_macro_f1', ascending=False); R.to_csv(O + 'model_selection.csv', index=False)
best = R.iloc[0]; print('\nBEST:', best.to_dict())

# refit the chosen configuration on fit + val, then evaluate once on test
cols = FSETS[best.features]; make = dict(models())[best.model]
trval = pd.concat([fit, val]); final = make().fit(trval[cols], trval.label)
joblib.dump(dict(model=final, columns=cols, classes=list(final.classes_)), O + 'clip_model.joblib')

out = {}
for name, part in [('A4 test, clean (E1)', test[(test.source == 'a4') & (test.variant == 'clean')]),
                   ('A4 test, shifted + noisy', test[(test.source == 'a4') & (test.variant == 'aug')]),
                   ('ESC-50 fold 5 background', test[test.source == 'esc50']),
                   ('All test', test)]:
    p = final.predict(part[cols])
    out[name] = dict(n=len(part), accuracy=round(accuracy_score(part.label, p), 4),
                     macro_f1=round(f1_score(part.label, p, average='macro'), 4))
    print(f'\n== {name}  n={len(part)}  acc={out[name]["accuracy"]:.3f}')
    labs = [c for c in CLASSES if c in set(part.label) | set(p)]
    print(pd.DataFrame(confusion_matrix(part.label, p, labels=labs), index=labs, columns=labs))
p = final.predict(test[cols]); print(classification_report(test.label, p, digits=3))
bgp = test[test.source == 'esc50'].assign(pred=final.predict(test[test.source == 'esc50'][cols]))
fa = bgp[bgp.pred != 'background'].groupby('category').size().sort_values(ascending=False).head(10)
print('\nESC-50 categories most often mistaken for a respiratory sound:\n', fa)
json.dump(dict(best=best.to_dict(), test=out), open(O + 'e1_results.json', 'w'), indent=2)
