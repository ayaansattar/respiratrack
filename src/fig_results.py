"""Confusion matrices, model comparison, feature-group importance, E2/E3/E4 comparison."""
import sys, numpy as np, pandas as pd, joblib
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from figs_style import *
from features import NAMES
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score
df = pd.concat([pd.read_pickle('cache/features.pkl'), pd.read_pickle('cache/features_fs.pkl')], ignore_index=True)
M = joblib.load('out/clip_model.joblib'); cols = M['columns']; labs = ['cough', 'throat_clear', 'speech', 'background']
te = df[df.split == 'test']

# --- 2: confusion matrices (row-normalised, counts shown) ---
parts = [('A4 test clips (477)', te[(te.source == 'a4') & (te.variant == 'clean')]),
         ('FluSense test windows (803)', te[te.source == 'flusense'])]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for a, (title, P) in zip(ax, parts):
    cm = confusion_matrix(P.label, M['model'].predict(P[cols]), labels=labs)
    rows = [i for i in range(4) if cm[i].sum() > 0]; cmr = cm[rows]; nr = cmr / cmr.sum(1, keepdims=True)
    a.imshow(nr, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(len(rows)):
        for j in range(4):
            a.text(j, i, f'{cmr[i, j]}', ha='center', va='center', fontsize=11, color='white' if nr[i, j] > .55 else TXT)
    a.set_xticks(range(4)); a.set_xticklabels([NAME[l] for l in labs], rotation=20)
    a.set_yticks(range(len(rows))); a.set_yticklabels([NAME[labs[r]] for r in rows])
    acc = np.trace(cm) / cm.sum(); a.set_title(f'{title}: {acc:.1%} accuracy', loc='left')
    a.set_xlabel('Predicted'); a.set_ylabel('Actual'); a.spines[:].set_visible(False)
fig.text(0.01, -0.03, 'Final model (A4 + ESC-50 + FluSense). Shading = share of each actual class. FluSense throat clears: only 9 test windows.', color=TXT2, fontsize=9)
plt.tight_layout(); plt.savefig('figs/2_confusion.png'); plt.close()

# --- 3: model comparison on val (macro F1) ---
R = pd.read_csv('out/model_selection_fs.csv').sort_values('val_macro_f1')
fig, a = plt.subplots(figsize=(7.5, 3.6))
best = R.val_macro_f1.max()
a.barh(R.model, R.val_macro_f1, color=['#257de0' if v == best else '#84b9f3' for v in R.val_macro_f1], height=.6)
for y, v in enumerate(R.val_macro_f1): a.text(v + .002, y, f'{v:.3f}', va='center', fontsize=10, color=TXT)
a.set_xlim(.68, .76); a.set_xlabel('Validation macro F1 (4 classes)'); a.grid(axis='x', color=GRID); a.set_axisbelow(True)
a.set_title('Model comparison: all within 0.034 F1', loc='left')
plt.tight_layout(); plt.savefig('figs/3_model_comparison.png'); plt.close()

# --- 4: feature-group importance (permutation by group, model trained on fit split, scored on val) ---
fit, val = df[df.split == 'fit'], df[df.split == 'val']
m = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=500, max_depth=8, random_state=0).fit(fit[cols], fit.label, sample_weight=compute_sample_weight('balanced', fit.label))
base = f1_score(val.label, m.predict(val[cols]), average='macro'); rng = np.random.default_rng(0)
G = {'MFCC means (13)': [c for c in cols if c.startswith('mfcc') and c.endswith('_mean')],
     'MFCC variation (13)': [c for c in cols if c.startswith('mfcc') and c.endswith('_std')],
     'MFCC change (13)': [c for c in cols if c.startswith('dmfcc')],
     'Loudness shape (4)': ['loud_frac', 'rms_rel_std', 'peak_to_mean', 'decay_time'],
     'Band energy (4)': [c for c in cols if c.startswith('band_')],
     'Centroid / rolloff (4)': [c for c in cols if c.startswith(('centroid', 'rolloff'))],
     'Flatness / ZCR (4)': [c for c in cols if c.startswith(('flatness', 'zcr'))],
     'Spectral flux (2)': ['flux_mean', 'flux_std']}
imp = {}
for g, cs in G.items():
    drops = []
    for _ in range(3):
        V = val[cols].copy(); idx = rng.permutation(len(V)); V[cs] = V[cs].values[idx]
        drops.append(base - f1_score(val.label, m.predict(V), average='macro'))
    imp[g] = np.mean(drops)
I = pd.Series(imp).sort_values(); I.to_csv('out/feature_group_importance.csv')
fig, a = plt.subplots(figsize=(7.5, 3.6))
a.barh(I.index, I.values, color='#257de0', height=.6)
for y, v in enumerate(I.values): a.text(v + .003, y, f'{v:.3f}', va='center', fontsize=10, color=TXT)
a.set_xlabel('Drop in validation macro F1 when the group is shuffled'); a.grid(axis='x', color=GRID); a.set_axisbelow(True)
a.set_title('Which features matter', loc='left'); a.set_xlim(0, I.max() * 1.18)
plt.tight_layout(); plt.savefig('figs/4_feature_importance.png'); plt.close()
print('base val F1', round(base, 3)); print(I.round(3))

# --- 5: E2 / E3 / E4 on synthetic test streams (final model) ---
A = pd.read_csv('out/final_synthetic_test.csv'); A = A[A.model == 'A4 + FluSense'].set_index('mode').loc[['E2', 'E3', 'E4']]
lab = ['E2 naive', 'E3 + gate,\nthresholds', 'E4 + split,\nmerge']
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (col, title, fmt) in zip(ax, [('f1', 'Event F1 (higher is better)', '{:.2f}'), ('fa_per_min', 'False alarms per minute', '{:.1f}'), ('duplicates', 'Duplicate detections', '{:.0f}')]):
    a.bar(lab, A[col], color=RAMP, width=.6)
    for x, v in enumerate(A[col]): a.text(x, v, fmt.format(v), ha='center', va='bottom', fontsize=11, color=TXT)
    a.set_title(title, loc='left'); a.set_ylim(0, A[col].max() * 1.2); a.grid(axis='y', color=GRID); a.set_axisbelow(True)
fig.text(0.01, -0.03, 'Synthetic test streams: 40 x 60 s, 199 events, settings frozen on validation streams, run once.', color=TXT2, fontsize=9)
plt.tight_layout(); plt.savefig('figs/5_detector_stages.png'); plt.close()
