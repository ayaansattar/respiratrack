// RespiraTrack final presentation. Run: node deck/build_deck.js
const pptxgen = require('pptxgenjs');
const fs = require('fs');
const path = require('path');
const { applyTheme } = require('/root/.claude/skills/synced/f0075e8c-fc39-4e8b-beeb-c843e1fb0cc3_29bcd877-4bd3-47b3-baa5-2df6e40bd9f9/pptx/scripts/apply_theme.js');

const ROOT = path.join(__dirname, '..');
const FIG = (f) => path.join(ROOT, 'figs', f);
const RESULTS = fs.existsSync(path.join(__dirname, 'real_results.json'))
  ? JSON.parse(fs.readFileSync(path.join(__dirname, 'real_results.json'))) : null;

const THEME = {
  name: 'RespiraTrack', headFontFace: 'Arial', bodyFontFace: 'Arial',
  colors: { dk1: '191919', lt1: 'FFFFFF', dk2: '17263D', lt2: 'EEF3F8', accent1: '257DE0', accent2: 'F47230',
            accent3: '00B894', accent4: 'F2A600', accent5: '8A8A8A', accent6: '0F4A96', hlink: '257DE0', folHlink: '0F4A96' },
};
const pres = new pptxgen();
pres.layout = 'LAYOUT_16x9';               // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'RespiraTrack'; pres.author = 'Ayaan Sattar, Gaurang Patil';
const C = pres.SchemeColor;
const MUTED = '5F6B7A';

// ---------- layouts ----------
pres.defineSlideMaster({
  title: 'DARK', background: { color: THEME.colors.dk2 },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 1.6, w: 8.8, h: 1.1, fontSize: 44, bold: true, color: 'FFFFFF', valign: 'bottom', align: 'left' }, text: '' } },
            { placeholder: { options: { name: 'body', type: 'body', x: 0.6, y: 2.8, w: 8.8, h: 1.8, fontSize: 18, color: 'CADCFC', valign: 'top' }, text: '' } }],
});
pres.defineSlideMaster({
  title: 'CONTENT', background: { color: 'FFFFFF' },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.5, y: 0.25, w: 9.0, h: 0.75, fontSize: 26, bold: true, color: THEME.colors.dk2, valign: 'middle', align: 'left', margin: 0 }, text: '' } }],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: MUTED },
});

const notes = (s, t) => s.addNotes(t);
function content(title, section) {
  const s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: section });
  s.addText(title, { placeholder: 'title' });
  return s;
}
function img(s, file, x, y, maxW, maxH, pxW, pxH, name) {   // fit inside a box, keep aspect, centre horizontally
  const r = Math.min(maxW / pxW, maxH / pxH); const w = pxW * r, h = pxH * r;
  s.addImage({ path: FIG(file), x: x + (maxW - w) / 2, y, w, h, objectName: name });
  return { w, h };
}
function card(s, x, y, w, h, head, body, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || 'EEF3F8' }, line: { color: opts.fill || 'EEF3F8' }, objectName: 'card' });
  s.addText(head, { x: x + 0.18, y: y + 0.12, w: w - 0.36, h: 0.4, fontSize: opts.headSize || 15, bold: true, color: opts.headColor || THEME.colors.dk2, margin: 0, isTextBox: true, valign: 'top' });
  s.addText(body, { x: x + 0.18, y: y + 0.55, w: w - 0.36, h: h - 0.65, fontSize: opts.bodySize || 13, color: '333333', margin: 0, isTextBox: true, valign: 'top', paraSpaceAfter: 4 });
}
const bullets = (arr) => arr.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < arr.length - 1 } }));

// ---------- 1. title ----------
pres.addSection({ title: 'Introduction' });
let s = pres.addSlide({ masterName: 'DARK', sectionTitle: 'Introduction' });
s.addText('RespiraTrack', { placeholder: 'title' });
s.addText([{ text: 'Detecting and counting coughs and throat clears in continuous phone audio', options: { breakLine: true } },
           { text: ' ', options: { breakLine: true } },
           { text: 'Ayaan Sattar · Gaurang Patil  |  CS328 Final Project  |  December 14, 2026', options: { fontSize: 14, color: '9DB4D6' } }], { placeholder: 'body' });
notes(s, '~15 s. Introduce the team and the one-line idea: turn a phone recording into a timestamped log of coughs and throat clears.');

// ---------- 2. problem + pipeline ----------
s = content('From pre-cut clips to continuous audio', 'Introduction');
s.addText('A4 classified 1-second clips that were already cut around each sound. Real audio is continuous: the start and end of each sound are unknown, events come close together, and speech and noise fill the gaps.',
  { x: 0.5, y: 1.1, w: 9.0, h: 0.75, fontSize: 15, color: '333333', margin: 0, isTextBox: true });
s.addText('Question: can a classifier trained on isolated sounds detect and count events in continuous audio, with and without background noise?',
  { x: 0.5, y: 1.9, w: 9.0, h: 0.55, fontSize: 14, italic: true, color: THEME.colors.accent6, margin: 0, isTextBox: true });
const steps = [['Phone mic', '16 kHz mono'], ['1 s windows', 'every 100 ms'], ['57 features', 'MFCC, spectral, loudness'],
               ['Classifier', '4 classes'], ['Detector (E4)', 'gate · split · merge'], ['Output', 'event log + cough episodes']];
const bw = 1.3, gap = 0.24, by = 2.85;
steps.forEach(([h, b], i) => {
  const x = 0.5 + i * (bw + gap);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: by, w: bw, h: 1.25, rectRadius: 0.1, fill: { color: i === 4 ? THEME.colors.accent1 : 'EEF3F8' }, line: { color: i === 4 ? THEME.colors.accent1 : 'EEF3F8' }, objectName: `step${i}` });
  s.addText([{ text: h, options: { bold: true, fontSize: 13, breakLine: true, color: i === 4 ? 'FFFFFF' : THEME.colors.dk2 } },
             { text: b, options: { fontSize: 11, color: i === 4 ? 'FFFFFF' : MUTED } }],
            { x: x + 0.06, y: by + 0.1, w: bw - 0.12, h: 1.05, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
  if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.03, y: by + 0.5, w: gap - 0.06, h: 0.25, fill: { color: 'B8C4D2' }, line: { color: 'B8C4D2' }, objectName: `arrow${i}` });
});
s.addText('Classes: cough · throat clear · speech · background (silence, noise, sneezes, laughing, typing…)', { x: 0.5, y: 4.35, w: 9.0, h: 0.4, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
notes(s, '~30 s. Problem statement and pipeline. The highlighted box is the new contribution over A4: the detector that turns window predictions into events.');

// ---------- 3. datasets ----------
pres.addSection({ title: 'Data' });
s = content('Data: public datasets train, our recordings test', 'Data');
const hdr = (t) => ({ text: t, options: { bold: true, color: 'FFFFFF', fill: { color: THEME.colors.dk2 } } });
const rows = [
  [hdr('Dataset'), hdr('Used for'), hdr('Participants / sources'), hdr('Instances')],
  ['A4 class data', 'Train · validate · clip test', '174 recording sessions', '3 coughs, 3 throat clears, 3 speech per session (1,566 one-second clips)'],
  ['FluSense (UMass)', 'Train · validate · test', '770 real-world clips (AudioSet)', '1,030 cough segments, 37 throat clears, speech, sneezes, sniffles (126 min)'],
  ['ESC-50', 'Background class', '2,000 clips, 49 sound types', 'Typing, doors, rain, laughing, sneezing… cut into 1 s windows'],
  [{ text: 'Our recordings', options: { bold: true } }, { text: 'Test only', options: { bold: true } }, '1 participant, 1 phone', '8 scripted files (R1–R6), about 10 min; never used for training or tuning'],
];
s.addTable(rows, { x: 0.5, y: 1.15, w: 9.0, colW: [1.6, 1.85, 2.15, 3.4], fontSize: 12, color: '333333', border: { type: 'solid', pt: 0.75, color: 'D5DDE6' }, valign: 'middle', rowH: [0.38, 0.62, 0.62, 0.55, 0.62], objectName: 'datasets' });
s.addText('Splits are by recording session (A4), clip (FluSense) and fold (ESC-50), so no person or clip appears in both training and test.',
  { x: 0.5, y: 4.55, w: 9.0, h: 0.5, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
notes(s, '~45 s. Rubric: dataset, number of participants, instances per participant. A4: 174 sessions x 9 clips. FluSense adds messy real-world audio. Our own recordings are the held-out test, one participant.');

// ---------- 4. windowing + processing ----------
s = content('Windowing and processing', 'Data');
const stats = [['1 s', 'window, every 100 ms (90% overlap)'], ['0.30 s', 'where every A4 event peaks: the cutting script aligned them'], ['~1 in 3', 'A4 "speech" clips is a held "ahhh", not talking']];
stats.forEach(([n, l], i) => {
  const x = 0.5 + i * 3.05;
  s.addText(n, { x, y: 1.15, w: 2.85, h: 0.8, fontSize: 40, bold: true, color: THEME.colors.accent1, margin: 0, isTextBox: true });
  s.addText(l, { x, y: 1.95, w: 2.85, h: 0.6, fontSize: 12, color: MUTED, margin: 0, isTextBox: true, valign: 'top' });
});
card(s, 0.5, 2.85, 4.4, 2.15, 'Augmentation (training only)', bullets(['Shift each event to a random position in the window', 'Mix in ESC-50 noise at 0–20 dB signal-to-noise', 'Random gain from −12 to +6 dB', '4 augmented copies of every A4 training clip']));
card(s, 5.1, 2.85, 4.4, 2.15, 'Cleaning', bullets(['Recordings 129 and 99 removed from training (labels swapped, found in A4)', 'All audio resampled to 16 kHz mono', 'FluSense bursts cut so each peaks at 0.3 s, like A4']));
notes(s, '~45 s. Window size and overlap for the rubric. Key insight: every A4 event sits at 0.3 s, so a model trained on raw clips learns where in the window to expect a cough. Augmentation fixes that.');

// ---------- 5. raw signals ----------
s = content('What the four classes look like', 'Data');
img(s, '1_class_examples.png', 0.5, 1.1, 9.0, 3.6, 2778, 1073, 'class examples');
s.addText('Coughs are one sharp broadband burst; throat clears are longer and rougher; speech changes continuously; background varies widely.',
  { x: 0.5, y: 4.8, w: 9.0, h: 0.45, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
notes(s, '~30 s. Raw signal illustrations for each class: waveform on top, spectrogram below.');

// ---------- 6. features + model ----------
pres.addSection({ title: 'Technical implementation' });
s = content('Features and model', 'Technical implementation');
card(s, 0.5, 1.1, 4.0, 3.95, 'Sensor: microphone only', [
  { text: '57 features per 1 s window (25 ms frames, 10 ms hop)', options: { bold: true, breakLine: true } },
  ...bullets(['MFCC 0–12: mean, variation, frame-to-frame change (39)', 'Band energy: <0.5, 0.5–2, 2–4, >4 kHz (4)', 'Loudness shape: loud fraction, peak-to-mean, decay (4)', 'Centroid, roll-off, flatness, zero crossings (8)', 'Spectral flux (2)']).map((b, i, a) => i === a.length - 1 ? { ...b, options: { ...b.options, breakLine: true } } : b),
  { text: 'Tested and dropped: onset features (rise time, attack) gave no gain.', options: { italic: true, color: MUTED } }], { bodySize: 12 });
img(s, '3_model_comparison.png', 4.7, 1.1, 4.8, 2.6, 1474, 694, 'model comparison');
s.addText('Grid search over 8 models; chosen on validation macro F1 with class-balanced weights. Final: gradient boosting (learning rate 0.1, depth 8).',
  { x: 4.7, y: 3.95, w: 4.8, h: 1.1, fontSize: 12, color: '333333', margin: 0, isTextBox: true, valign: 'top' });
notes(s, '~60 s. Rubric: sensors, features, model, splits, grid search. Splits: train / validation / test by recording or clip. Test sets were run once, after everything was frozen.');

// ---------- 7. detector ----------
s = content('From window predictions to events: E2 → E3 → E4', 'Technical implementation');
const det = [['E2: naive', 'Every run of consecutive windows with the same top class (cough or throat clear) becomes one event.'],
             ['E3: + gate and threshold', 'Windows must be 20 dB louder than the room\'s noise floor, and the model must be at least 85% confident.'],
             ['E4: + split and merge', 'Smooth over 0.5 s; split regions at loudness peaks; re-classify each burst with its peak at 0.3 s; merge repeats < 0.4 s apart. Episodes: ≥ 2 coughs within 2 s.']];
det.forEach(([h, b], i) => card(s, 0.5 + i * 3.05, 1.15, 2.85, 2.35, h, b, { fill: i === 2 ? 'DCEAFB' : 'EEF3F8', bodySize: 13 }));
s.addText('All settings were tuned on 40 synthetic 60-second streams built from validation data only (training clips placed on background audio at known times), then frozen.',
  { x: 0.5, y: 3.8, w: 9.0, h: 0.8, fontSize: 13, color: '333333', margin: 0, isTextBox: true });
notes(s, '~60 s. This is the new contribution. E2 is the baseline from the proposal; E3 and E4 add one stage each, so each gain can be attributed.');

// ---------- 8. confusion ----------
pres.addSection({ title: 'Results' });
s = content('Clip results: cough vs throat clear is the hard pair', 'Results');
img(s, '2_confusion.png', 0.5, 1.05, 9.0, 3.75, 2185, 960, 'confusion matrices');
s.addText('Speech is almost never confused. Real-world FluSense audio is harder: background noise is the main source of false coughs.',
  { x: 0.5, y: 4.85, w: 9.0, h: 0.4, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
notes(s, '~45 s. Confusion matrices for the final model on two held-out test sets. A4 89.3%, FluSense 71.0%. Main confusion: cough vs throat clear.');

// ---------- 9. features ----------
s = content('What worked: variation over time and augmentation', 'Results');
img(s, '4_feature_importance.png', 0.5, 1.1, 5.2, 3.0, 1474, 694, 'feature importance');
card(s, 5.95, 1.1, 3.55, 1.25, '58% → 84%', 'accuracy on shifted, noisy A4 clips without vs with augmentation', { headSize: 22, headColor: THEME.colors.accent1, bodySize: 12 });
card(s, 5.95, 2.5, 3.55, 1.25, '0.034 F1', 'spread between all 8 models: features mattered more than the model', { headSize: 22, headColor: THEME.colors.accent1, bodySize: 12 });
s.addText('How the spectrum changes across the second (MFCC variation) matters most; band energy and loudness shape follow.',
  { x: 0.5, y: 4.25, w: 9.0, h: 0.6, fontSize: 13, color: '333333', margin: 0, isTextBox: true });
notes(s, '~45 s. Feature importance by shuffling each group on validation data. Same lesson as A4: feature design beats model choice.');

// ---------- 10. detector results ----------
s = content('E4 cuts false alarms from 11.4 to 1.8 per minute', 'Results');
img(s, '5_detector_stages.png', 0.5, 1.1, 9.0, 3.0, 2383, 754, 'detector stages');
s.addText('Synthetic test streams (40 × 60 s, 199 events), run once with frozen settings. E4 removes duplicate counts entirely; recall drops from 0.89 to 0.69.',
  { x: 0.5, y: 4.3, w: 9.0, h: 0.6, fontSize: 13, color: '333333', margin: 0, isTextBox: true });
notes(s, '~30 s. The hypothesis from the proposal holds: post-processing reduces false alarms and duplicates while keeping useful recall.');

// ---------- 11. timeline ----------
s = content('What the detector sees', 'Results');
img(s, '6_timeline_mixed.png', 0.5, 1.0, 9.0, 4.1, 1430 * 2, 682 * 2, 'timeline');
s.addText('Naive E2 fires repeatedly at the edges of speech; E4 keeps only the real events.', { x: 0.5, y: 5.1, w: 8.5, h: 0.35, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
notes(s, '~30 s. One mixed test stream: loudness, class probabilities, true events, E2 and E4 detections.');

// ---------- 12. our recordings ----------
s = content('Counting on our own phone recordings', 'Results');
if (RESULTS) {
  s.addTable(RESULTS.table, { x: 0.5, y: 1.1, w: 9.0, fontSize: 12, color: '333333', border: { type: 'solid', pt: 0.75, color: 'D5DDE6' }, objectName: 'real results' });
  s.addText(RESULTS.caption, { x: 0.5, y: 4.6, w: 9.0, h: 0.6, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
} else {
  s.addText('Results from the 8 test recordings are added here after the one-time test run.', { x: 0.5, y: 2.3, w: 9.0, h: 0.8, fontSize: 18, color: MUTED, align: 'center', margin: 0, isTextBox: true });
}
notes(s, '~45 s. The real test: one participant, scripted files, counts compared with what was actually performed. R5 has no events, so every detection there is a false alarm.');

// ---------- 13. FluSense trade-off ----------
s = content('Adding real-world data: a trade-off', 'Results');
const H = (t) => ({ text: t, options: { bold: true, color: 'FFFFFF', fill: { color: THEME.colors.dk2 } } });
s.addTable([
  [H('Test'), H('A4 + ESC-50'), H('+ FluSense')],
  ['A4 clips, clean', { text: '92.7%', options: { bold: true } }, '89.3%'],
  ['FluSense clips (real-world)', '52.2%', { text: '71.0%', options: { bold: true } }],
  ['Cough bouts found in FluSense audio (E4)', '52%', { text: '73%', options: { bold: true } }],
  ['Synthetic streams: event F1 (E4)', { text: '0.72', options: { bold: true } }, '0.67'],
  ['Synthetic streams: false alarms / min (E4)', '2.1', { text: '1.8', options: { bold: true } }],
], { x: 0.5, y: 1.15, w: 9.0, colW: [4.6, 2.2, 2.2], fontSize: 13, color: '333333', border: { type: 'solid', pt: 0.75, color: 'D5DDE6' }, rowH: 0.45, objectName: 'flusense table' });
s.addText('FluSense was chosen as the main model on validation data (tied F1, half the false alarms) before any test run. Both models are reported.',
  { x: 0.5, y: 4.2, w: 9.0, h: 0.7, fontSize: 13, color: '333333', margin: 0, isTextBox: true });
notes(s, '~30 s. Comparison of training data, like comparing sensors: clean scripted clips alone do not generalise to messy audio.');

// ---------- 14. conclusions ----------
pres.addSection({ title: 'Conclusions' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Conclusions' });
s.addText('Conclusions', { placeholder: 'title' });
card(s, 0.5, 1.1, 2.85, 3.9, 'What we learned', bullets(['A classifier is not a detector: post-processing mattered as much as the model', 'Training clips hide shortcuts (every event at 0.3 s)', 'Features beat model choice, again']));
card(s, 3.575, 1.1, 2.85, 3.9, 'Main findings', bullets(['E4: 84% fewer false alarms than naive, no duplicates', 'Real-world data: +19 points on FluSense audio', 'Throat clears remain the weakest class']));
card(s, 6.65, 1.1, 2.85, 3.9, 'Challenges', bullets(['Two pivots: bus vs car, then activity data', 'One participant, voluntary coughs', 'Only 37 throat clears in FluSense', 'Drinking and speech cause false alarms']));
notes(s, '~60 s. Wrap up, then Q&A.');

(async () => {
  const out = path.join(__dirname, 'RespiraTrack.pptx');
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log('wrote', out);
})();
