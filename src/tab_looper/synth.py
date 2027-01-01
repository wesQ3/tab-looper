"""An acoustic guitar made from six plucked-string models, played from the song's own notation."""
import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

try:
    from numba import njit
except ImportError:                                              # works, but far slower
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

SR = 44100
OPEN = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
RING = {6: 7., 5: 6.5, 4: 6., 3: 5., 2: 4.2, 1: 3.6}             # seconds to fade by 60 dB
DULL = {6: .36, 5: .33, 4: .30, 3: .25, 2: .15, 1: .12}
BODY = [(96, .75, .030), (188, .95, .026), (232, .5, .022), (360, .45, .018), (430, .5, .016),
        (580, .45, .012), (760, .4, .010), (1100, .4, .008), (1700, .45, .006), (2600, .5, .004)]


@njit(cache=True)
def _string(exc, per, gain, s):
    n = len(exc)
    y = np.zeros(n)
    for i in range(n):
        d = per[i] - s
        k = int(d)
        f = d - k
        j = i - k
        if j < 3:
            y[i] = exc[i]
            continue
        a = -f * (f - 1) * (f - 2) / 6
        b = (f + 1) * (f - 1) * (f - 2) / 2
        c = -(f + 1) * f * (f - 2) / 2
        e = (f + 1) * f * (f - 1) / 6
        x0 = a * y[j + 1] + b * y[j] + c * y[j - 1] + e * y[j - 2]
        x1 = a * y[j] + b * y[j - 1] + c * y[j - 2] + e * (y[j - 3] if j >= 3 else 0.)
        y[i] = exc[i] + gain[i] * ((1 - s) * x0 + s * x1)
    return y


class Guitar:
    """Collect notes with `note`, `mute` and `tap`, then call `render`."""

    def __init__(self, seconds, tuning=0, seed=7):
        self.n = int(seconds * SR)
        self.tuning = tuning
        self.rng = np.random.default_rng(seed)
        self.ev = {s: [] for s in range(1, 7)}
        self.taps = []

    def note(self, t, s, fret, vel=.8, art=""):
        self.ev[s].append((max(0, t), fret, vel, art))

    def mute(self, t, strings=range(1, 7)):
        for s in strings:
            self.ev[s].append((max(0, t), None, 0, "x"))

    def tap(self, t, vel=1.):
        self.taps.append((max(0, t), vel))
        self.mute(t)

    def _one(self, s, evs):
        exc, per, g = np.zeros(self.n), np.full(self.n, 100.), np.zeros(self.n)
        evs = sorted(evs, key=lambda e: e[0])
        for i, (t, f, vel, art) in enumerate(evs):
            a = int(t * SR)
            b = min(self.n, int(evs[i + 1][0] * SR) if i + 1 < len(evs) else self.n)
            if a >= self.n:
                break
            if f is None:
                per[a:b] = per[a - 1] if a else 100
                g[a:b] = .80 if s > 3 else .86
                continue
            p = SR / (440 * 2 ** ((OPEN[s] + f + self.tuning - 69) / 12))
            per[a:b] = p
            if art == "s" and i and evs[i - 1][1] is not None:    # the finger travels, arriving on the beat
                k = min(int(.07 * SR), a - int(evs[i - 1][0] * SR))
                if k > 1:
                    per[a - k:a] = np.geomspace(per[a - k], p, k)
            g[a:b] = 10 ** (-3 * p / SR / (.42 if art == "m" else RING[s] * .93 ** f))
            if i + 1 < len(evs) and evs[i + 1][3] not in ("h", "p", "s"):
                g[max(a, b - int(.012 * SR)):b] = .75             # the finger lands before it plucks again
            L = int(round(p))
            br = {"m": .10, "h": .16, "p": .22, "s": .12}.get(art, .20 + .32 * vel)
            z = np.random.default_rng(100 * s + f).standard_normal(L * 2)
            for _ in range(2):
                z = lfilter([br], [1, br - 1], z)
            tri = np.interp(np.arange(L * 2) % L, [0, .17 * L, L], [0, 1, 0])
            w = z / (z.std() + 1e-9) * .55 + np.diff(tri, prepend=0) * L * .32
            k = max(1, int(L * .14))                              # where along the string it is picked
            w[k:] = w[k:] - .85 * w[:-k].copy()
            w = w[:L] - w[:L].mean()
            w *= np.hanning(L + 16)[8:-8] ** .15
            w *= .42 * (L / 220) ** .25 / (w.std() + 1e-9) * vel
            w *= {"h": .34, "p": .42, "m": .95, "s": .12}.get(art, 1.) * (1.18 if s <= 2 else 1.)
            e = min(self.n, a + L)
            exc[a:e] += w[:e - a]
        return _string(exc, per, g, DULL[s])

    def render(self):
        out = np.zeros(self.n)
        for s, evs in self.ev.items():
            if evs:
                out += self._one(s, evs)
        t = np.arange(int(.35 * SR)) / SR
        ir = np.zeros(len(t))
        ir[0] = 1
        for f, G, d in BODY:
            ir += G / (d * SR / 2) * np.sin(2 * np.pi * f * t) * np.exp(-t / d)
        dry = fftconvolve(out, ir)[:self.n]
        for t0, v in self.taps:
            L = int(.16 * SR)
            q = np.arange(L) / SR
            th = np.sin(2 * np.pi * 105 * q) * np.exp(-q / .035) * 2.4
            th += lfilter([.25], [1, -.75], self.rng.standard_normal(L)) * np.exp(-q / .009) * 2.2
            a = int(t0 * SR)
            e = min(self.n, a + L)
            if a < self.n:
                dry[a:e] += th[:e - a] * v
        dry = lfilter(*butter(2, 65 / (SR / 2), "high"), dry)
        L = int(1.3 * SR)
        q = np.arange(L) / SR
        st = []
        for ch in range(2):
            r = np.random.default_rng(20 + ch).standard_normal(L) * np.exp(-q / .23)
            r[:int(.012 * SR)] = 0
            r = lfilter([.35], [1, -.65], r)
            st.append(dry + .17 * fftconvolve(dry, r / np.sqrt((r ** 2).sum()))[:self.n])
        return np.stack(st, 1)


def play_bar(g, ev, at, level=1.):
    """Play one parsed bar. `at` maps a step number in the bar to seconds."""
    j = g.rng.normal
    for e in ev:
        t = at(e["t"]) + j(0, .0025)
        beat = e["t"] % 2 == 0
        if e["kind"] == "tap":
            g.tap(t, level)
        elif e["kind"] in ("down", "up"):
            gap = .0105 if e["kind"] == "down" else .007
            v = (.74 if e["acc"] else .50) * level * (1.06 if beat else .95) * (.8 if len(e["notes"]) == 6 else .9)
            for i, n in enumerate(e["notes"]):
                g.note(t + i * gap, n["s"], n["f"], v * g.rng.uniform(.93, 1.05) * (1.12 if n["opt"] else 1), n["art"])
        else:
            for i, n in enumerate(e["notes"]):
                v = (.92 if n["s"] >= 4 and beat else .74) * (1.1 if n["opt"] else 1) * (1.12 if n["s"] == 1 else 1)
                if n["art"] == "m":
                    v = .95 if beat else .72
                g.note(t + i * .004, n["s"], n["f"], v * level * g.rng.uniform(.95, 1.05), n["art"])


def finish(x, rms=.125):
    """Set the overall level and round off peaks."""
    x = x * rms / (np.sqrt((x ** 2).mean()) + 1e-9)
    return np.where(np.abs(x) > .6, np.sign(x) * (.6 + .36 * np.tanh((np.abs(x) - .6) / .36)), x)


def render_song(song, tail=4., start=None):
    """The guitar part for a whole song. Time 0 is bar 1, and it follows the recording's bar times."""
    T = np.array(song.times) - (song.times[0] if start is None else start)
    g = Guitar(T[-1] + tail, song.tuning)
    prev = None
    for b, (f, k) in enumerate(song.order):
        shapes, ev = song.bar(f["part"], k, f["plain"])
        at = lambda s, b=b: T[b] + s / song.slots * (T[b + 1] - T[b])
        for i, sh in enumerate(shapes):                          # fingers leave the old chord
            if prev and prev != sh["fr"]:
                g.mute(at(i * song.slots / len(shapes)) - .012, [s for s in range(1, 7) if prev[6 - s] != sh["fr"][6 - s]])
            prev = sh["fr"]
        play_bar(g, ev, at, f["level"])
    return finish(g.render())
