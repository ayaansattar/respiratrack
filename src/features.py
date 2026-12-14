"""Per-window features: the A4 set (minus absolute peak time) plus onset features.

Frames: 25 ms (400 samples) every 10 ms (160 samples) at 16 kHz.
Total 60 features:
  MFCC 0-12 mean (13), std (13), std of frame-to-frame change (13)
  energy-weighted mean/std of centroid, 85% rolloff, flatness, zero-crossing rate (8)
  spectral flux mean/std (2)
  band energy ratios 0-500, 500-2k, 2k-4k, 4k-8k Hz (4)
  loudness: fraction of frames within 12 dB of peak, relative RMS std, peak-to-mean RMS, decay time (4)
  onset (new): rise time, attack energy share, max loudness slope (3)
"""
import numpy as np, librosa

SR, N_FFT, HOP = 16000, 400, 160
FREQS = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
BANDS = [(0, 500), (500, 2000), (2000, 4000), (4000, 8001)]
NAMES = ([f'mfcc{i}_mean' for i in range(13)] + [f'mfcc{i}_std' for i in range(13)] +
         [f'dmfcc{i}_std' for i in range(13)] +
         [f'{f}_{s}' for f in ('centroid', 'rolloff', 'flatness', 'zcr') for s in ('mean', 'std')] +
         ['flux_mean', 'flux_std'] + [f'band_{lo}_{hi}' for lo, hi in BANDS] +
         ['loud_frac', 'rms_rel_std', 'peak_to_mean', 'decay_time'] +
         ['rise_time', 'attack_share', 'max_rise_slope'])


def _wstats(v, w):
    m = np.sum(w * v); return m, np.sqrt(np.sum(w * (v - m) ** 2))


def features(x):
    x = np.asarray(x, np.float32)
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP, center=False)) ** 2   # power spectrogram
    mel = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=40)
    mf = librosa.feature.mfcc(S=librosa.power_to_db(mel + 1e-10), n_mfcc=13)
    rms = np.sqrt(S.mean(0)) + 1e-9
    w = rms ** 2 / np.sum(rms ** 2)                                                   # energy weights per frame
    cen = librosa.feature.spectral_centroid(S=np.sqrt(S), sr=SR)[0]
    rol = librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=SR, roll_percent=0.85)[0]
    flat = librosa.feature.spectral_flatness(S=np.sqrt(S) + 1e-10)[0]
    zcr = librosa.feature.zero_crossing_rate(x, frame_length=N_FFT, hop_length=HOP, center=False)[0][:S.shape[1]]
    mag = np.sqrt(S); mag = mag / (mag.sum(0, keepdims=True) + 1e-10)
    flux = np.sqrt((np.diff(mag, axis=1) ** 2).sum(0))
    tot = S.sum() + 1e-12
    bands = [S[(FREQS >= lo) & (FREQS < hi)].sum() / tot for lo, hi in BANDS]

    db = 20 * np.log10(rms); pk = rms.argmax(); t = np.arange(len(rms)) * HOP / SR
    loud_frac = np.mean(db > db.max() - 12)
    after = np.where(rms[pk:] < 0.1 * rms[pk])[0]
    decay = (after[0] if len(after) else len(rms) - pk) * HOP / SR
    # onset: first frame (before the peak) above 10% of the peak
    on = np.where(rms[:pk + 1] >= 0.1 * rms[pk])[0][0]
    rise = (pk - on) * HOP / SR
    e = rms ** 2; ev_end = pk + (after[0] if len(after) else len(rms) - pk)
    attack_share = e[on:on + 5].sum() / (e[on:max(ev_end, on + 1)].sum() + 1e-12)   # first 50 ms of the event
    slope = np.max(np.diff(db)) if len(db) > 1 else 0.0

    f = np.concatenate([mf.mean(1), mf.std(1), np.diff(mf, axis=1).std(1),
                        [*_wstats(cen, w), *_wstats(rol, w), *_wstats(flat, w), *_wstats(zcr, w)],
                        [flux.mean(), flux.std()], bands,
                        [loud_frac, rms.std() / rms.mean(), rms.max() / rms.mean(), decay, rise, attack_share, slope]])
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
