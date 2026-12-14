"""One-time test runs with FROZEN settings for both models:
 (a) synthetic test streams (event-level, onset within 0.5 s)
 (b) FluSense held-out clips as real continuous audio (segment-level: FluSense marks cough BOUTS, not single coughs)
"""
import sys, json, numpy as np, pandas as pd, joblib, soundfile as sf
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from run_detector import run; from evaluate import summarise
from detector import window_probs, detect
MODELS = {'A4 only': (joblib.load('out_a4only/clip_model.joblib'), json.load(open('out_a4only/detector_config.json')), '_a4only'),
          'A4 + FluSense': (joblib.load('out/clip_model.joblib'), json.load(open('out/detector_config.json')), '')}
rows = []
for name, (M, cfg, suf) in MODELS.items():
    for mode in ['E2', 'E3', 'E4']:
        S = run('test', mode, cfg[mode], model=M, probs_suffix=suf); rows.append(dict(model=name, mode=mode, **summarise(S, len(S))))
A = pd.DataFrame(rows); A.to_csv('out/final_synthetic_test.csv', index=False)
print('(a) synthetic test streams\n', A[['model', 'mode', 'precision', 'recall', 'f1', 'cough_f1', 'throat_clear_f1', 'fa_per_min', 'duplicates', 'episode_recall', 'episode_precision']].to_string(index=False))


meta = pd.read_csv(FS + 'metadata.csv'); split = pd.read_csv('cache/flusense_file_split.csv', index_col=0).split
test_files = [f for f in split.index if split[f] == 'test']
out = []
for name, (M, cfg, _) in MODELS.items():
    for mode in ['E2', 'E4']:
        seg_hit = seg_tot = pred_in = pred_tot = 0; minutes = 0.0
        for f in test_files:
            x, _ = sf.read(FS + 'audio/' + f, dtype='float32'); minutes += len(x) / 16000 / 60
            if len(x) < 16000: continue
            key = (name, f)
            if key not in globals().setdefault('_pc', {}): _pc[key] = window_probs(x, M)
            t, P = _pc[key]; E = detect(x, t, P, M, mode, cfg[mode]); E = E[E.label == 'cough']
            segs = meta[(meta.filename == f) & (meta.label == 'cough')][['start', 'end']].values
            seg_tot += len(segs); seg_hit += sum(((E.peak_s >= s - .25) & (E.peak_s <= e + .25)).any() for s, e in segs)
            pred_tot += len(E); pred_in += sum(any(s - .25 <= p <= e + .25 for s, e in segs) for p in E.peak_s)
        out.append(dict(model=name, mode=mode, cough_bouts=seg_tot, bout_recall=round(seg_hit / seg_tot, 3),
                        cough_precision=round(pred_in / max(pred_tot, 1), 3), false_coughs_per_min=round((pred_tot - pred_in) / minutes, 2)))
B = pd.DataFrame(out); B.to_csv('out/final_flusense_continuous.csv', index=False)
print(f'\n(b) FluSense held-out clips as continuous audio ({len(test_files)} clips, {minutes:.1f} min)\n', B.to_string(index=False))
