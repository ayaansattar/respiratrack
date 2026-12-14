"""Step 6: synthetic 60-second streams with known event times, built only from training-side data.

val  streams: A4 val recordings + ESC-50 fold 4  -> used to tune the detector
test streams: A4 test recordings + ESC-50 fold 5 -> used once, as a preview, after freezing

Scenarios mirror the recording protocol:
  S1 isolated : 3 coughs + 3 throat clears, >= 5 s apart, quiet room
  S2 mixed    : speech blocks with 3 coughs + 3 throat clears in between
  S3 clusters : 2 clusters of 2-3 coughs (one episode each) + 2 single coughs
  S4 noisy    : S2 layout over a continuous noise bed (rain, fan-like machines, engine...) at 5-15 dB SNR
  S5 negative : speech + everyday transients (laughing, sneezing, knocking, typing...), no coughs or throat clears
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, numpy as np, pandas as pd
SR, LEN = 16000, 60
C = CACHE
STATIONARY = ['rain', 'wind', 'washing_machine', 'vacuum_cleaner', 'engine', 'airplane', 'crackling_fire', 'sea_waves', 'train', 'helicopter']
TRANSIENT = ['laughing', 'sneezing', 'door_wood_knock', 'footsteps', 'keyboard_typing', 'mouse_click', 'drinking_sipping', 'clapping', 'can_opening', 'breathing']


def env_db(x, hop=160):
    n = len(x) // hop; f = x[:n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def event_segment(x, drop_db=20):
    """Cut the event out of a 1 s A4 clip: contiguous region around the peak within drop_db of it."""
    db = env_db(x); pk = db.argmax(); on = pk; end = pk
    while on > 0 and db[on - 1] > db[pk] - drop_db: on -= 1
    while end < len(db) - 1 and db[end + 1] > db[pk] - drop_db: end += 1
    a, b = max(0, on * 160 - 800), min(len(x), (end + 1) * 160 + 1600)   # 50 ms before, 100 ms after
    seg = x[a:b].copy(); fade = min(160, len(seg) // 4)
    seg[:fade] *= np.linspace(0, 1, fade); seg[-fade:] *= np.linspace(1, 0, fade)
    return seg, (on * 160 - a) / SR, ((end + 1) * 160 - a) / SR       # segment, onset & end inside it


def fade(x, n=160):
    x = x.copy(); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n); return x


class Builder:
    def __init__(self, split, seed):
        d = np.load(C + 'data.npz'); self.A, self.B = d['a4_audio'], d['bg_audio']
        ma = pd.read_csv(C + 'data_a4.csv'); mb = pd.read_csv(C + 'data_bg.csv')
        self.ma = ma[(ma.split == split) & ~ma.bad]
        esc_split = {'val': 'val', 'test': 'test'}[split]
        self.mb = mb[mb.split == esc_split]
        self.rng = np.random.default_rng(seed)
        self.recs = sorted(self.ma.recording.unique())

    def clip(self, label, rec=None):
        m = self.ma[self.ma.label == label]
        if rec is not None and (m.recording == rec).any(): m = m[m.recording == rec]
        r = m.iloc[self.rng.integers(len(m))]
        return self.A[r.name], int(r.recording)

    def esc(self, cats):
        m = self.mb[self.mb.category.isin(cats)]
        c = self.rng.choice(sorted(m.category.unique())); m = m[m.category == c]
        src = self.rng.choice(sorted(m.recording.unique()))
        w = m[m.recording == src].sort_values('win')
        return np.concatenate([self.B[i] for i in w.index]), c

    def bed(self, noisy, ref_rms):
        if noisy:
            parts, cat = [], None
            while sum(map(len, parts)) < LEN * SR:
                x, cat = self.esc([cat] if cat else STATIONARY)
                if np.sqrt(np.mean(x ** 2)) > 1e-3: parts.append(fade(x, 800))
            b = np.concatenate(parts)[:LEN * SR]; snr = self.rng.uniform(5, 15)
        else:
            b = np.cumsum(self.rng.normal(0, 1, LEN * SR)); b = np.diff(np.r_[0, b]) * 0.7 + self.rng.normal(0, 1, LEN * SR) * 0.3
            cat, snr = 'room_tone', self.rng.uniform(25, 40)
        b = b / (np.sqrt(np.mean(b ** 2)) + 1e-12) * ref_rms / 10 ** (snr / 20)
        return b.astype(np.float32), cat, snr

    def build(self, scenario):
        rng = self.rng; items = []                     # (kind, audio, onset_in_item, end_in_item, label, cluster)
        rec = rng.choice(self.recs)
        def ev(label, r=None, cl=None):
            x, rr = self.clip(label, r); s, on, en = event_segment(x); items.append(('event', s, on, en, label, cl, rr))
        def speech_block():
            r = rng.choice(self.recs); clips = [self.clip('speech', r)[0] for _ in range(rng.integers(2, 4))]
            s = np.concatenate([fade(c) for c in clips]); items.append(('speech', s, 0, len(s) / SR, 'speech', None, r))
        def transient():
            x, c = self.esc(TRANSIENT); db = env_db(x); k = np.where(db > db.max() - 25)[0]
            s = fade(x[max(0, k[0] * 160 - 800):min(len(x), (k[-1] + 1) * 160 + 800)])
            items.append(('transient', s, 0, len(s) / SR, c, None, None))
        if scenario == 'S1':
            for lab in rng.permutation(['cough'] * 3 + ['throat_clear'] * 3): ev(lab)
        elif scenario in ('S2', 'S4'):
            labs = list(rng.permutation(['cough'] * 3 + ['throat_clear'] * 3))
            for i in range(6): speech_block(); ev(labs[i])
            speech_block()
        elif scenario == 'S3':
            order = rng.permutation(['c1', 'c2', 's', 's'])
            for k, o in enumerate(order):
                if o == 's': ev('cough')
                else:
                    r = rng.choice(self.recs)
                    for _ in range(rng.integers(2, 4)): ev('cough', r, cl=f'{o}')
        elif scenario == 'S5':
            for _ in range(6): speech_block(); transient()
        # place items in time
        dur = sum(len(i[1]) for i in items) / SR
        is_cluster = [i[5] is not None for i in items]
        n_gap = len(items) + 1; free = LEN - 1.0 - dur
        gaps = rng.dirichlet(np.ones(n_gap)) * free
        for k in range(1, len(items)):                 # inside a cluster: short gaps; between clusters: >= 8 s
            if is_cluster[k] and items[k][5] == items[k - 1][5]: gaps[k] = rng.uniform(0.3, 1.2)
        if scenario == 'S1': gaps[1:-1] = np.maximum(gaps[1:-1], 5 - 0.6)
        if scenario == 'S3':
            for k in range(1, len(items)):
                if not (is_cluster[k] and items[k][5] == items[k - 1][5]): gaps[k] = max(gaps[k], 6.0)
        scale = (LEN - 0.5 - dur) / gaps.sum() if gaps.sum() > LEN - 0.5 - dur else 1.0
        if scale < 1:   # shrink only the gaps that are not fixed intra-cluster gaps
            fixed = np.array([k > 0 and k < len(items) and is_cluster[k] and items[k][5] == items[k - 1][5] for k in range(n_gap)])
            room = (LEN - 0.5 - dur) - gaps[fixed].sum(); gaps[~fixed] *= room / gaps[~fixed].sum()
        sig = np.zeros(LEN * SR, np.float32); truth = []; t = gaps[0]
        for k, (kind, s, on, en, lab, cl, rr) in enumerate(items):
            a = int(t * SR); s = s[:len(sig) - a]; sig[a:a + len(s)] += s
            truth.append(dict(kind=kind, label=lab, start_s=t + on, end_s=t + en, cluster=cl, recording=rr))
            t += len(s) / SR + gaps[k + 1]
        ev_rms = [np.sqrt(np.mean(i[1] ** 2)) for i in items if i[0] == 'event'] or [np.sqrt(np.mean(i[1] ** 2)) for i in items]
        bed, cat, snr = self.bed(scenario == 'S4', float(np.median(ev_rms)))
        sig = np.clip(sig + bed, -1, 1)
        T = pd.DataFrame(truth)
        # episodes: >= 2 coughs with <= 2 s between the end of one and the onset of the next
        T['episode'] = None; ep = 0; c = T[T.label == 'cough'].sort_values('start_s')
        grp, prev_end, cur = [], -1e9, []
        for i, r in c.iterrows():
            if r.start_s - prev_end <= 2.0: cur.append(i)
            else:
                if len(cur) >= 2: grp.append(cur)
                cur = [i]
            prev_end = r.end_s
        if len(cur) >= 2: grp.append(cur)
        for g in grp: T.loc[g, 'episode'] = f'ep{ep}'; ep += 1
        return sig, T, dict(bed=cat, bed_snr_db=round(snr, 1))


if __name__ == '__main__':
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for split, seed in [('val', 1), ('test', 2)]:
        b = Builder(split, seed); audio, truths, info = [], [], []
        for sc in ['S1', 'S2', 'S3', 'S4', 'S5']:
            for k in range(n_per):
                sid = f'{split}_{sc}_{k:02d}'; x, T, inf = b.build(sc)
                audio.append((x * 32767).astype(np.int16)); truths.append(T.assign(stream=sid)); info.append(dict(stream=sid, scenario=sc, **inf))
        np.save(C + f'streams_{split}.npy', np.stack(audio))
        T = pd.concat(truths); T.to_csv(C + f'streams_{split}_truth.csv', index=False); pd.DataFrame(info).to_csv(C + f'streams_{split}_info.csv', index=False)
        ev = T[T.kind == 'event']
        print(split, len(audio), 'streams |', ev.label.value_counts().to_dict(), '| episodes', T.episode.dropna().nunique() if False else T.groupby('stream').episode.nunique().sum(),
              '| events per scenario', ev.merge(pd.DataFrame(info), on='stream').groupby('scenario').size().to_dict())
