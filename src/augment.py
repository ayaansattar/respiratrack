"""Training-time augmentation: random time shift, background noise at a random SNR, random gain."""
import numpy as np

SR = 16000


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


def time_shift(x, rng, lo=-0.25, hi=0.55):
    """Move the clip by a random offset (seconds); empty space gets a faint noise floor.
    A4 events peak at ~0.30 s, so the default range lands them anywhere from ~0.05 s to ~0.85 s."""
    s = int(rng.uniform(lo, hi) * SR)
    y = np.zeros_like(x)
    if s >= 0: y[s:] = x[:len(x) - s]
    else: y[:s] = x[-s:]
    floor = np.percentile(np.abs(x), 10) + 1e-5
    gap = (np.arange(len(x)) < s) if s >= 0 else (np.arange(len(x)) >= len(x) + s)
    y[gap] = rng.normal(0, floor, gap.sum())
    return y


def add_noise(x, noise, snr_db):
    n = noise / rms(noise) * rms(x) / (10 ** (snr_db / 20))
    return x + n


def augment(x, noise_pool, rng, shift=True, snr_choices=(None, 20, 10, 5, 0), gain_db=(-12, 6)):
    y = time_shift(x, rng) if shift else x.copy()
    snr = snr_choices[rng.integers(len(snr_choices))]
    if snr is not None:
        y = add_noise(y, noise_pool[rng.integers(len(noise_pool))], snr)
    y = y * 10 ** (rng.uniform(*gain_db) / 20)
    return np.clip(y, -1, 1).astype(np.float32)
