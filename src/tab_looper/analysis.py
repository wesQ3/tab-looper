"""Measure a recording: tempo, bar times, tuning, chords, sections, level and groove.

This finds harmony and timing only. It does not transcribe melodies or lyrics.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter, stft

SR = 22050
HOP = 256
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
CHORDS = [n + q for q in ("", "m") for n in NOTES]          # 24 states
_T = np.zeros((24, 12))
for _i in range(24):
    for _k in ((0, 4, 7) if _i < 12 else (0, 3, 7)):
        _T[_i, (_i + _k) % 12] = 1
    _T[_i, _i % 12] += .2
_T -= _T.mean(1, keepdims=True)


# ---------------------------------------------------------------- rhythm
def _flux(x, lo=0, hi=SR):
    f, _, Z = stft(x, SR, nperseg=1024, noverlap=1024 - HOP)
    M = np.log1p(200 * np.abs(Z[(f >= lo) & (f < hi)]))
    e = np.maximum(0, np.diff(M, axis=1)).sum(0)
    return np.maximum(e - np.convolve(e, np.ones(43) / 43, "same"), 0)


def _comb(e, t, bpm):
    w = 2j * np.pi * t * bpm / 60
    return (abs((e * np.exp(-w)).sum()) + abs((e * np.exp(-2 * w)).sum())) / (e.sum() + 1e-9)


def _phase(e, t, beat):
    return (-np.angle((e * np.exp(-2j * np.pi * t / beat)).sum()) / 2 / np.pi * beat) % beat


def find_tempo(on, lo=60, hi=200):
    """Best tempo and up to three candidates. Half and double time are a judgement call."""
    t = np.arange(len(on)) * HOP / SR
    n = int(20 * SR / HOP)
    win = [(on[i:i + n], t[i:i + n]) for i in range(0, max(1, len(on) - n + 1), n)]
    grid = np.arange(lo, hi, .5)
    s = np.array([np.mean([_comb(e, q, b) for e, q in win]) for b in grid])
    s = s * np.exp(-.5 * (np.log2(grid / 115) / .9) ** 2)       # mild pull towards common tempos
    pk = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1]] or [int(s.argmax())]
    pk = sorted(pk, key=lambda i: -s[i])[:3]
    best = grid[pk[0]]
    for step, span in ((.05, .8), (.01, .08)):
        g = np.arange(best - span, best + span + step / 2, step)
        best = g[np.argmax([np.mean([_comb(e, q, b) for e, q in win]) for b in g])]
    near = np.mean([_comb(e, q, best) for e, q in win])
    g = np.arange(best - .1, best + .1, .002)                   # a whole-song fit is sharper, if the tempo is steady
    c = [_comb(on, t, b) for b in g]
    whole = g[np.argmax(c)] if max(c) > .6 * near else best
    return float(whole), [float(grid[i]) for i in pk]


def _attack(x, beats):
    """Seconds to add so that beat times sit on the attacks. Folds the song on its beats at 1 ms steps."""
    hop = SR // 1000
    y = np.diff(x, 2, prepend=[0, 0]) ** 2                      # treble only: drum and pick attacks
    e = np.add.reduceat(y, np.arange(0, len(y) - hop, hop))
    e = np.log(np.convolve(e, np.ones(4) / 4)[:len(e)] + 1e-9)  # looks back only, so it never reads early
    at = np.round(beats * SR / hop).astype(int)
    at = at[(at > 80) & (at < len(e) - 80)]
    if len(at) < 8:
        return 0.
    m = np.mean([e[i - 70:i + 70] for i in at], 0)
    rise = m[6:] - m[:-6]
    return float((rise.argmax() + 2 - 70) * hop / SR)


def track_beats(on, bpm, tight=100.):
    """Beat times that may speed up and slow down (dynamic programming after Ellis, 2007)."""
    B = 60 / bpm * SR / HOP
    e = np.convolve(on, np.hanning(5) / np.hanning(5).sum(), "same")
    e = e / (e.std() + 1e-9)
    gap = np.arange(int(round(B / 2)), int(round(2 * B)) + 1)
    cost = -tight * np.log(gap / B) ** 2
    score, back = e.copy(), np.full(len(e), -1)
    for i in range(gap[-1], len(e)):
        v = score[i - gap] + cost
        j = int(v.argmax())
        score[i], back[i] = e[i] + v[j], i - gap[j]
    i = len(e) - int(B) + int(score[-int(B):].argmax())
    out = [i]
    while back[i] >= 0:
        i = int(back[i])
        out.append(i)
    b = np.array(out[::-1]) * HOP / SR
    return savgol_filter(b, 9, 2) if len(b) > 9 else b


def beat_grid(x, on, bpm):
    """Beat times, how far they wander from an even grid (ms), and the tempo.

    An even grid is used when it fits, because it is steadier than any tracker.
    """
    t = np.arange(len(on)) * HOP / SR
    b = track_beats(on, bpm)
    env = np.array([np.sqrt((x[int(p * SR):int((p + .4) * SR)] ** 2).mean() + 1e-12) for p in b])
    k = np.where(env > .25 * np.median(env))[0]                 # judge steadiness where the band is playing
    beat = 60 / bpm
    p0 = _phase(on, t, beat)
    # Distance to the nearest even eighth note. A tracker slip lands on another eighth, so it does not count as drift.
    r = (b[k] - p0 + beat / 4) % (beat / 2) - beat / 4
    r = (r - np.median(r) + beat / 4) % (beat / 2) - beat / 4
    if (np.abs(r) < .02).mean() >= .5:
        drift = float(np.median(np.abs(r)) * 1000)
        beats = p0 + np.arange(int((t[-1] - p0) / beat) + 1) * beat
    else:
        step, first = np.polyfit(k, b[k], 1)
        drift = float(np.percentile(np.abs(b[k] - first - step * k), 90) * 1000)
        beats, bpm = b, 60 / step
    return beats + _attack(x, beats), drift, bpm


# ---------------------------------------------------------------- harmony
class Harmony:
    def __init__(self, x):
        f, self.t, Z = stft(x, SR, nperseg=8192, noverlap=8192 - 1024)
        P = np.abs(Z)
        A = P.mean(1)
        self.cents = self._cents(f, A)
        P = np.maximum(P - median_filter(P, (41, 1)), 0) ** .6      # drums are flat across pitch
        midi = np.round(69 + 12 * np.log2(np.maximum(f, 1) / 440) - self.cents / 100).astype(int) % 12
        self.bass, self.full = (np.stack([P[(midi == c) & (f >= a) & (f < b)].sum(0) for c in range(12)])
                                for a, b in ((55, 170), (110, 1300)))

    @staticmethod
    def _cents(f, A):
        k = [i for i in np.where((f > 150) & (f < 1500))[0]
             if A[i] > A[i - 1] and A[i] > A[i + 1] and A[i] > 2 * np.median(A[max(0, i - 15):i + 15])]
        if not k:
            return 0.
        z = 0
        for i in k:
            a, b, g = np.log(A[i - 1:i + 2] + 1e-12)
            m = 12 * np.log2((i + .5 * (a - g) / (a - 2 * b + g)) * f[1] / 440)
            z += A[i] * np.exp(2j * np.pi * m)
        return float(np.angle(z) / 2 / np.pi * 100)

    def score(self, a, b):
        k = (self.t >= a + .04) & (self.t < b - .04)
        if not k.any():
            return np.zeros(24)
        F, B = self.full[:, k].mean(1), self.bass[:, k].mean(1)
        F, B = F / (F.sum() + 1e-9), B / (B.sum() + 1e-9)
        return 3 * _T @ F + .8 * np.tile(B, 2)


def find_key(S):
    """Pick the major key whose seven chords explain the song best (also names the relative minor)."""
    m = S.mean(0) - S.mean()
    best = max(range(12), key=lambda k: m[[(k + d) % 12 for d in (0, 5, 7)]].sum() * 1.05
               + m[[12 + (k + d) % 12 for d in (2, 4, 9)]].sum())
    home = [(best + d) % 12 for d in (0, 5, 7)] + [12 + (best + d) % 12 for d in (2, 4, 9)]
    return best, home


def decode(S, home, per_bar, stay=.25):
    """Viterbi over chord scores, with a cost for changing (dearer inside a bar)."""
    S = S.copy()
    out = np.ones(24, bool)
    out[home] = False
    S[:, out] -= .15
    V, back = S[0].copy(), []
    for i in range(1, len(S)):
        pen = stay * (1. if i % per_bar == 0 else 1.8)
        j = int(V.argmax())
        jump = V[j] - pen
        back.append(np.where(V >= jump, np.arange(24), j))
        V = np.maximum(V, jump) + S[i]
    path = [int(V.argmax())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    return path[::-1]


# ---------------------------------------------------------------- form
def _norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def find_sections(feat, unit=4, min_len=8):
    """Cut on a grid of `unit` bars where the music changes, then letter the repeats."""
    n = len(feat)
    G = np.stack([feat[i:i + unit].reshape(-1) for i in range(0, n - unit + 1, unit)])  # one row per phrase
    m = len(G)
    if m < 2:
        return [dict(label="A", start=0, bars=n)]
    sim = _norm(G) @ _norm(G).T
    level = feat[:, -1]
    nov = np.zeros(m)
    for i in range(1, m):
        a, b = range(max(0, i - 2), i), range(i, min(m, i + 2))
        within = np.mean([sim[p, q] for s in (a, b) for p in s for q in s])
        nov[i] = within - np.mean([sim[p, q] for p in a for q in b]) + .5 * abs(
            level[a[0] * unit:i * unit].mean() - level[i * unit:(b[-1] + 1) * unit].mean())
    nov *= [1 + .35 * (i % 2 == 0) + .35 * (i % 4 == 0) for i in range(m)]     # songs favour 8 and 16 bars
    cut, k = [0], max(1, min_len // unit)
    for i in sorted(range(1, m), key=lambda i: -nov[i]):
        if nov[i] > nov[1:].mean() + .25 * nov[1:].std() and all(abs(i - c) >= k for c in cut) and m - i >= k:
            cut.append(i)
    cut = sorted(cut) + [m]
    secs, reps = [], []
    for a, b in zip(cut, cut[1:]):
        lab = None
        for r, (c, d) in reps:
            q = min(b - a, d - c)
            if b - a == d - c and np.mean([sim[a + j, c + j] for j in range(q)]) > .93:
                lab = r
                break
        if lab is None:
            lab = chr(65 + len(reps)) if len(reps) < 26 else f"S{len(reps)}"
            reps.append((lab, (a, b)))
        secs.append(dict(label=lab, start=a * unit, bars=(b - a) * unit))
    secs[-1]["bars"] = n - secs[-1]["start"]
    return secs


def _db(x, a, b):
    y = x[int(a * SR):int(b * SR)]
    return round(float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)), 1) if len(y) else -180.


def shift(chord, semis):
    root, q = (chord[:-1], "m") if chord.endswith("m") else (chord, "")
    return NOTES[(NOTES.index(root) + semis) % 12] + q


# ---------------------------------------------------------------- everything together
def analyse(x, bpm=None, meter=4, bar1=None, tuning=0, sections=None, on_step=lambda s: None):
    """Return a dict of findings. `tuning` is semitones from standard (-2 = down a whole step, +2 = capo 2).

    `sections` may be a list of (name, first bar, bars), with bar 0 the first, to replace the automatic guess.
    """
    dur = len(x) / SR
    on_step("tempo and beats")
    on = _flux(x)
    cands = []
    if bpm is None:
        bpm, cands = find_tempo(on)
    beats, drift, bpm = beat_grid(x, on, bpm)
    beats = beats[(beats >= 0) & (beats < dur)]

    on_step("chords")
    H = Harmony(x)
    Sb = np.array([H.score(a, b) for a, b in zip(beats, beats[1:])])
    env = 20 * np.log10(np.sqrt(np.convolve(x.astype(float) ** 2, np.ones(2205) / 2205, "same"))[::441] + 1e-9)
    loud = np.median(env)
    lev = lambda a, b, q=50: float(np.percentile(env[int(a * 50):max(int(a * 50) + 1, int(b * 50))], q))

    # beat 1: where the harmony changes most
    nov = np.zeros(meter)
    d = np.abs(np.diff(Sb, axis=0)).sum(1)
    for i, v in enumerate(d):
        if lev(beats[i], beats[i + 1]) > loud - 25:
            nov[(i + 1) % meter] += v
    down = int(nov.argmax())
    order = np.sort(nov)[::-1]
    if bar1 is not None:
        i = int(np.abs(beats - bar1).argmin())
        first, down = i, i % meter
    else:                                                      # first bar that is loud all the way through
        starts = range(down, len(beats) - meter, meter)
        first = next((i for i in starts if lev(beats[i], beats[i + meter], 25) > loud - 12), down)
    bars = beats[first::meter]
    n = len(bars) - 1
    while n > 1 and lev(bars[n - 1], bars[n]) < loud - 30:     # drop the silent tail
        n -= 1
    bars = bars[:n + 1]
    if n < 2:
        raise ValueError("Too little music was found to measure. Try giving bpm and bar1 yourself.")

    # chords: two slots a bar when the meter is even, otherwise one a beat
    per = 2 if meter % 2 == 0 else meter
    edge = np.concatenate([np.linspace(a, b, per, endpoint=False) for a, b in zip(bars, bars[1:])] + [bars[-1:]])
    S = np.array([H.score(a, b) for a, b in zip(edge, edge[1:])])
    keyn, home = find_key(S)

    on_step("sections")
    if sections:
        secs = [dict(label=str(l), start=int(a), bars=int(b)) for l, a, b in sections]
        if any(s["start"] < 0 or s["bars"] < 1 or s["start"] + s["bars"] > n for s in secs):
            raise ValueError(f"Sections must fit inside bars 0 to {n}.")
    else:
        L = np.array([lev(a, b) for a, b in zip(bars, bars[1:])])
        feat = np.concatenate([_norm(S.reshape(n, -1) - S.mean()), (np.clip(L - loud, -30, 10)[:, None]) / 20], 1)
        secs = find_sections(feat)

    # repeats of a section vote together, which steadies noisy bars
    P = S.copy()
    for lab in {s["label"] for s in secs}:
        same = [s for s in secs if s["label"] == lab]
        for b in range(max(s["bars"] for s in same)):
            idx = [s["start"] + b for s in same if b < s["bars"]]
            for h in range(per):
                P[[i * per + h for i in idx]] = S[[i * per + h for i in idx]].mean(0)
    path = decode(P, home, per)
    chords = []
    for b in range(n):
        slots = []
        for h in range(per):
            i = b * per + h
            q = P[i].copy()
            c = path[i]
            q[[c % 12, c % 12 + 12]] = -9                      # major against minor on one root: trust the key
            alt = int(q.argmax())
            slots.append(dict(chord=CHORDS[c], shape=shift(CHORDS[c], -tuning), alt=shift(CHORDS[alt], -tuning),
                              margin=round(float(P[i][c] - P[i][alt]), 2)))
        chords.append(slots)

    low, high = _flux(x, 40, 120), _flux(x, 2500, 9000)
    ft = np.arange(len(on)) * HOP / SR
    for s in secs:
        a, b = s["start"], s["start"] + s["bars"]
        s["time"] = round(float(bars[a]), 3)
        s["level_db"] = _db(x, bars[a], bars[b])
        pos = np.interp(ft + .012, bars, np.arange(n + 1), left=-1, right=-1)
        k = (pos >= a - .03) & (pos < b - .03)
        slot = np.round((pos[k] % 1) * meter * 2)
        near = np.abs((pos[k] % 1) * meter * 2 - slot) < .3
        prof = lambda e: [float(e[k][near & (slot % (meter * 2) == j)].mean() if (near & (slot % (meter * 2) == j)).any() else 0)
                          for j in range(meter * 2)]
        for nm, e in (("low", low), ("high", high)):
            v = np.array(prof(e))
            s["accents_" + nm] = [round(float(q), 2) for q in v / (v.max() + 1e-9)]

    return dict(duration=round(dur, 2), bpm=round(float(bpm), 3), bpm_candidates=cands, meter=meter,
                bar_times=[round(float(b), 4) for b in bars], drift_ms=round(drift, 1), steady=bool(np.ptp(np.diff(beats)) < .001),
                downbeat_confidence=round(float(order[0] / (order[1] + 1e-9)), 2) if meter > 1 else 1,
                tuning_cents=round(H.cents, 1), tuning=tuning,
                key=f"{NOTES[keyn]} major / {NOTES[(keyn + 9) % 12]} minor", chords=chords, sections=secs,
                level_db=[_db(x, i * dur / 150, (i + 1) * dur / 150) for i in range(150)])


def bar_name(slots, unsure=.08):
    """'Am', or 'Am|C' when the chord changes inside the bar. A '?' marks a close call."""
    out = []
    for s in slots:
        t = s["shape"] + ("?" if s["margin"] < unsure else "")
        if not out or out[-1].rstrip("?") != s["shape"]:
            out.append(t)
    return "|".join(out)


def report(a):
    mm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
    out = [f"Length {mm(a['duration'])}   {a['bpm']:.2f} bpm   {a['meter']} beats a bar   {a['key']} (sounding)",
           f"Bar 1 at {a['bar_times'][0]:.2f} s   {len(a['bar_times']) - 1} bars   tuning {a['tuning_cents']:+.0f} cents   "
           f"{'steady tempo' if a['steady'] else 'tempo wanders by ' + str(round(a['drift_ms'])) + ' ms'}   beat 1 confidence {a['downbeat_confidence']}x"]
    if a["bpm_candidates"]:
        out.append("Other tempo readings: " + ", ".join(f"{b:.1f}" for b in a["bpm_candidates"]))
    out.append("Chord names are the shapes you finger" + (f" (guitar at {a['tuning']:+d} semitones)" if a["tuning"] else "")
               + ". '?' marks a close call to check by ear.")
    for s in a["sections"]:
        out.append(f"\n{s['label']}  {mm(s['time'])}  bars {s['start'] + 1}-{s['start'] + s['bars']}  {s['level_db']} dB")
        names = [bar_name(c) for c in a["chords"][s["start"]:s["start"] + s["bars"]]]
        out += ["   | " + " | ".join(names[i:i + 4]) + " |" for i in range(0, len(names), 4)]
        close = [f"bar {b + 1} {q['shape']} or {q['alt']}" for b in range(s["start"], s["start"] + s["bars"])
                 for q in a["chords"][b][:1] if q["margin"] < .08]
        if close:
            out.append("   close calls: " + ", ".join(close))
        out.append("   accents low " + " ".join(f"{v:.1f}" for v in s["accents_low"]) + "   high "
                   + " ".join(f"{v:.1f}" for v in s["accents_high"]))
    return "\n".join(out)
