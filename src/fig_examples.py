"""Raw-signal examples: waveform + spectrogram for each class."""
import sys, numpy as np, pandas as pd, librosa
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from paths import *; from figs_style import *
d = np.load('cache/data.npz'); A, B = d['a4_audio'], d['bg_audio']; ma = pd.read_csv('cache/data_a4.csv'); mb = pd.read_csv('cache/data_bg.csv')
rec = ma[(ma.split == 'test') & ~ma.bad].recording.unique()[4]
pick = {'cough': ma[(ma.recording == rec) & (ma.label == 'cough')].index[0],
        'throat_clear': ma[(ma.recording == rec) & (ma.label == 'throat_clear')].index[0],
        'speech': ma[(ma.recording == rec) & (ma.label == 'speech') & (ma.clip_idx == 2)].index[0]}
bgi = mb[(mb.category == 'keyboard_typing') & (mb.split == 'test')].index
bgi = bgi[np.argmax([np.sqrt(np.mean(B[i] ** 2)) for i in bgi])]
sigs = {k: A[i] for k, i in pick.items()}; sigs['background'] = B[bgi]
fig, ax = plt.subplots(2, 4, figsize=(14, 5.2), gridspec_kw=dict(height_ratios=[1, 1.5]))
t = np.arange(16000) / 16000
for j, (k, x) in enumerate(sigs.items()):
    x = x / (np.abs(x).max() + 1e-9)
    ax[0, j].plot(t, x, color=COL[k], lw=.6); ax[0, j].set_ylim(-1.05, 1.05); ax[0, j].set_xlim(0, 1)
    ax[0, j].set_title(NAME[k] + (' (typing)' if k == 'background' else ''), color=TXT, loc='left')
    ax[0, j].set_yticks([]); ax[0, j].set_xticklabels([])
    S = librosa.amplitude_to_db(np.abs(librosa.stft(x, n_fft=400, hop_length=160)), ref=np.max)
    ax[1, j].imshow(S, origin='lower', aspect='auto', extent=[0, 1, 0, 8], cmap='Blues', vmin=-70, vmax=0)
    ax[1, j].set_xlabel('Time (s)')
    if j == 0: ax[1, j].set_ylabel('Frequency (kHz)'); ax[0, j].set_ylabel('Waveform')
    else: ax[1, j].set_yticklabels([])
fig.text(0.01, -0.02, f'Cough, throat clear and speech: A4 test recording {rec}. Background: ESC-50 fold 5. Spectrogram: 25 ms frames, 10 ms hop, darker = louder.', color=TXT2, fontsize=9)
plt.tight_layout(); plt.savefig('figs/1_class_examples.png'); print('ok', rec)
