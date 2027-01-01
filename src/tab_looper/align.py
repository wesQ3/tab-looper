"""Line a written tab up with a recording of it, then say where the two disagree.

The tab gives the notes and their order. The recording gives the time of each one, and so the rhythm, the bar times,
the repeats and the tuning. This is far more reliable than finding the notes by ear, as `transcribe.py` has to.
"""
import numpy as np
from scipy.signal import stft

from . import notation, tabtext, transcribe
from .analysis import CHORDS, HOP, SR, _T, _flux, find_tempo
from .notation import SongError

FPS = SR / HOP
FINE = 64                                                     # samples between looks when placing an attack
OPEN = transcribe.OPEN
PITCHES = range(28, 100)
JUMP = 2.                                                     # cost of leaving the written order, in units of one note
NONE = -1e9


# ---------------------------------------------------------------- what the recording sounds like
class _Sound:
    """How much each pitch grows at each moment, and where the attacks are."""

    def __init__(self, x):
        self.x = x
        f, _, Z = stft(x, SR, nperseg=4096, noverlap=4096 - HOP)
        M = np.log1p(200 * np.abs(Z[f < 5200])).astype("f4")
        del Z
        lag = int(.045 * FPS) + 1
        D = np.zeros_like(M)
        D[:, lag // 2:-(lag - lag // 2)] = np.maximum(M[:, lag:] - M[:, :-lag], 0)
        self.n, sal = M.shape[1], []
        for m in PITCHES:
            f0, v, w = 440 * 2 ** ((m - 69) / 12), 0, 0
            for h in range(1, 9):
                b = int(round(h * f0 * 4096 / SR))
                if b + 2 < len(D):
                    v, w = v + h ** -.5 * D[b - 1:b + 2].max(0), w + h ** -.5
            sal.append(v / w)
        self.sal = np.array(sal)
        self.all = self.sal[39 - PITCHES[0]:80 - PITCHES[0]].mean(0)
        _, _, Z = stft(x, SR, nperseg=512, noverlap=512 - FINE)
        K = np.log1p(200 * np.abs(Z)).astype("f4")
        e = np.zeros(K.shape[1])
        e[2:] = np.maximum(K[:, 2:] - K[:, :-2], 0)[4:].mean(0)
        e = np.convolve(e, np.hanning(7) / 3, "same")
        self.attack = e / (np.percentile(e, 98) + 1e-9)
        k = HOP // FINE
        pad = np.pad(self.attack, (k // 2, k * 2))
        self.hit = np.array([pad[i * k:i * k + k].max() for i in range(self.n)])

    def fit(self, notes, soft=False, tuning=0):
        """How well every frame suits these notes starting there. About 1.4 is a clear match."""
        o = np.mean([self.sal[OPEN[s] + f + tuning - PITCHES[0]] for s, f, _ in notes], 0) - .6 * self.all
        return o / (np.percentile(o, 99.5) + 1e-9) + (.15 if soft else .45) * np.clip(self.hit, 0, 1.2)

    def settle(self, t, soft=False):
        """Move a time onto the nearest attack, if one is close."""
        i, w = int(round(t * SR / FINE)), int(.035 * SR / FINE)
        a = max(0, i - w)
        q = self.attack[a:i + w + 1]
        if soft or not len(q):
            return t
        q = q * np.exp(-((np.arange(a, a + len(q)) - i) / w) ** 2)
        return (a + int(q.argmax())) * FINE / SR if q.max() > .25 else t


# ---------------------------------------------------------------- finding the path
def _path(obs, ends, order=False, lo=.07, hi=2.6, fps=FPS):
    """Best times for a chain of events, as [(event, frame)].

    `obs` is (events, frames), already less the score of a chance match. `ends` lists the last event of each tab line.
    Unless `order` is set, any line may follow any other for a fixed cost, which is how repeats are found.
    """
    E, N = obs.shape
    r = np.arange(max(1, int(lo * fps)), int(hi * fps) + 1)
    pen = (-.05 * (np.log(r / fps / .35) / .6) ** 2).astype("f4")[:, None]
    first = np.r_[0, np.array(ends[:-1], int) + 1]
    ends = np.array(ends)
    S = len(ends)
    jump = np.full((S, S), NONE if order else -JUMP, "f4")       # [next line, line before]
    jump[np.arange(1, S), np.arange(S - 1)] = 0
    V = np.full((N + len(r) + r[0], E), NONE, "f4")              # padded in front, so early frames need no special case
    off = V.shape[0] - N
    back, gap = np.full((N, E), -1, "i4"), np.zeros((N, E), "i2")
    begin = np.full(E, NONE, "f4")
    begin[first] = NONE if order else -JUMP
    begin[0] = 0
    inner = np.setdiff1d(np.arange(E), first)
    O = obs.T.astype("f4")
    for t in range(N):
        P = V[t + off - r[-1]:t + off - r[0] + 1][::-1] + pen
        j = P.argmax(0)
        top = P[j, np.arange(E)]
        best, src = begin.copy(), np.full(E, -1)
        best[inner], src[inner], gap[t, inner] = top[inner - 1], inner - 1, r[j[inner - 1]]
        q = jump + top[ends]
        k = q.argmax(1)
        v = q[np.arange(S), k]
        use = v > best[first]
        best[first[use]], src[first[use]], gap[t, first[use]] = v[use], ends[k[use]], r[j[ends[k[use]]]]
        V[t + off], back[t] = best + O[t], src
    last = V[off:].copy()
    mid = np.setdiff1d(np.arange(E), ends)
    last[:, mid] -= JUMP                                         # a recording may stop early, but rarely does
    t, e = np.unravel_index(last.argmax(), last.shape)
    score, out = float(last[t, e]), []
    while e >= 0:
        out.append((int(e), int(t)))
        t, e = t - gap[t, e], back[t, e]
    return out[::-1], score


def _tighten(obs, at, want, band=.3):
    """Place events again near `at` seconds, now that the time from each to the next is known to be about `want`."""
    w = int(band * FPS)
    look = [np.clip(np.arange(int(t * FPS) - w, int(t * FPS) + w + 1), 0, obs[0].shape[0] - 1) for t in at]
    cost, back = obs[0][look[0]], []
    for i in range(1, len(at)):
        d = (look[i][:, None] - look[i - 1][None]) / FPS
        pen = np.where(d > .02, -.35 * np.clip(np.log(np.maximum(d, .02) / max(want[i - 1], .04)) / .16, -2, 2) ** 2, NONE)
        q = cost[None] + pen
        b = q.argmax(1)
        back.append(b)
        cost = q[np.arange(len(b)), b] + obs[i][look[i]]
    k = int(cost.argmax())
    out = [look[-1][k]]
    for i in range(len(at) - 2, -1, -1):
        k = back[i][k]
        out.append(look[i][k])
    return np.array(out[::-1]) / FPS


def _shrink(o, k):
    """Keep the best of every k frames, for a quick first look."""
    n = o.shape[1] // k * k
    return o[:, :n].reshape(len(o), -1, k).max(2)


# ---------------------------------------------------------------- bars and rhythm
def _downbeats(t, down):
    """Bar start times from the first note of every tab bar. Part bars, such as a pickup, are joined to their neighbour."""
    full = np.diff(t)
    D = float(np.median(full))
    near = full[(full > .7 * D) & (full < 1.4 * D)]
    D = float(np.median(near)) if len(near) else D
    c = [q for q, d in zip(t, down) if d]
    if len(c) < 2:
        raise SongError("The tab needs at least two bars that begin with a note.")
    out, i = [c[0]], 1
    if c[1] - c[0] < .75 * D:                                    # starts with a pickup
        out, i = [c[1] - D, c[1]], 2
    while i < len(c):
        g = (c[i] - out[-1]) / D
        if g < .75 and i + 1 < len(c) and .75 <= (c[i + 1] - out[-1]) / D <= 1.3:
            i += 1
            continue
        for k in range(1, int(round(g))):                        # bars that begin with a rest
            out.append(out[-1] + (c[i] - out[-1]) / (round(g) - k + 1))
        out.append(c[i])
        i += 1
    return np.array(out), D


def _even(b):
    """The same bars on an even grid, if the recording keeps one."""
    i = np.arange(len(b))
    step, first = np.polyfit(i, b, 1)
    for _ in range(4):
        r = np.abs(b - first - step * i)
        k = r <= max(.02, 2 * np.median(r))
        if k.sum() > 2:
            step, first = np.polyfit(i[k], b[k], 1)
    r = np.abs(b - first - step * i)
    return (first + step * i, True) if np.median(r) < .012 and np.percentile(r, 85) < .035 else (b, False)


def _mend(obs, t, bars):
    """Place notes again where a bar came out far too short or long although its neighbours make up for it.

    That happens when the tab has notes the recording does not. `bars` lists the events that begin a bar.
    """
    s = t[bars]
    g = np.diff(s)
    D = float(np.median(g))
    odd = np.abs(np.log(g / D)) > np.log(1.25)
    t, j = t.copy(), 0
    while j < len(g):
        if not odd[j]:
            j += 1
            continue
        k = j
        while k < len(g) and odd[k]:
            k += 1
        if k - j > 1 and abs((s[k] - s[j]) / D - (k - j)) < .2 * (k - j):
            e = np.arange(bars[j], bars[k] + 1)
            a, b = max(0, int((s[j] - .1) * FPS)), int((s[k] + .1) * FPS) + 1
            at = np.arange(a, min(b, obs[0].shape[0])) / FPS
            O = np.array([obs[i][a:b] for i in e])
            for n, want in zip(range(j, k + 1), np.linspace(s[j], s[k], k - j + 1)):
                O[bars[n] - e[0]] -= 1.5 * ((at - want) / (.1 * D if j < n < k else .03)) ** 2
            path, _ = _path(O, [len(e) - 1], True)
            if len(path) == len(e):
                t[e] = at[[q for _, q in path]]
        j = k
    return t


GRID = 12                                                     # finest steps in a beat: holds halves, thirds and quarters
_ENTER = {1: 0., 2: .15, 3: .6, 4: .6}                       # cost of splitting a beat this many ways


def _quantise(p, beat, trust=None, enter=None):
    """Steps for rising positions given in beats, and the cost. Each beat is split one way: whole, halves, thirds or quarters.

    `trust` is how much each position counts, from 0 to 1.
    """
    trust = np.ones(len(p)) if trust is None else trust
    if enter is None:                                            # a split that is rare in the piece needs better evidence
        pos, split, _ = _quantise(p, beat, trust, _ENTER)
        beats = {int(k) // GRID: int(d) for k, d in zip(pos, split) if d > 1}
        trip = (sum(d == 3 for d in beats.values()) + .5) / (len(beats) + 1)
        return _quantise(p, beat, trust, {d: c - (d > 1) * .7 * float(np.log(trip if d == 3 else 1 - trip)) for d, c in _ENTER.items()})
    p = np.asarray(p, float) * GRID
    states = {(None, 1): (0., None)}
    trail = []
    for q, w in zip(p, trust):
        new = {}
        for k in range(int(round(q)) - 5, int(round(q)) + 6):
            miss = .5 * w * min(((q - k) / GRID * beat / .035) ** 2, 12)
            for d in _ENTER:
                if k % GRID % (GRID // d):
                    continue
                best = None
                for (k0, d0), (c, _) in states.items():
                    if k0 is not None and k <= k0:
                        continue
                    if k0 is not None and k // GRID == k0 // GRID:
                        if d != d0:
                            continue
                    else:
                        c += enter[d] + (.5 if k0 is not None and d > 1 < d0 and (d == 3) != (d0 == 3) else 0)
                    if best is None or c < best[0]:
                        best = (c, (k0, d0))
                if best:
                    new[k, d] = (best[0] + miss, best[1])
        if not new:                                              # crowded beyond a quarter of a beat: take the next step
            (k0, d0), (c, _) = min(states.items(), key=lambda v: v[1][0])
            new[k0 + 1, 4] = (c + 12, (k0, d0))
        trail.append(new)
        states = new
    key = min(states, key=lambda v: states[v][0])
    total, out = states[key][0], []
    for new in trail[::-1]:
        out.append(key)
        key = new[key][1]
    out = out[::-1]
    return np.array([k for k, _ in out]), np.array([d for _, d in out]), total


# ---------------------------------------------------------------- everything together
def align(x, text, tuning=None, meter=None, form=None, on_step=lambda s: None):
    """Match tab `text` to recording `x`. `form` is the order the tab's lines are played in, counting from 1."""
    tab = tabtext.parse(text)
    L = tab["lines"]
    if form:
        if any(not 1 <= k <= len(L) for k in form):
            raise SongError(f"The tab has lines 1 to {len(L)}, so the form cannot use {[k for k in form if not 1 <= k <= len(L)]}.")
        seq = [k - 1 for k in form]
    else:
        seq = list(range(len(L)))
    ev, ends = [], []                                            # the tab as one list, in the order to search
    for k in seq:
        for b, bar in enumerate(L[k]):
            ev += [dict(line=k, bar=b, i=i, first=i == 0, col=e["col"], notes=e["notes"], soft=all(n[2] for n in e["notes"]))
                   for i, e in enumerate(bar["events"])]
        if not ends or len(ev) - 1 > ends[-1]:
            ends.append(len(ev) - 1)

    on_step("the sound")
    snd = _Sound(x)
    fits = lambda q: np.array([snd.fit(e["notes"], e["soft"], q) for e in ev])

    on_step("the tuning")
    low, high = min(OPEN[s] + f for e in ev for s, f, _ in e["notes"]), max(OPEN[s] + f for e in ev for s, f, _ in e["notes"])
    tries, score = [q for q in range(-5, 8) if low + q >= PITCHES[0] and high + q <= PITCHES[-1]], {}
    for q in sorted(set(tries) | ({tuning} if tuning is not None else set())):
        p, v = _path(_shrink(fits(q), 3), ends, True, lo=.1, fps=FPS / 3)
        score[q] = v / len(p) if len(p) >= min(8, len(ev)) else 0.
    best = max(score, key=score.get)
    use = best if tuning is None else tuning
    chance = float(np.median([v for q, v in score.items() if q != best]))

    on_step("the notes")
    obs = fits(use)
    floor = chance + .3 * max(0., score[use] - chance)           # a line must beat chance to be worth adding
    path, _ = _path(obs - floor, ends, bool(form))
    if len(path) < 4:
        raise SongError("The tab does not fit this recording. Check that it is the same arrangement.")
    ids = [e for e, _ in path]
    t = np.array([snd.settle(k / FPS, ev[e]["soft"]) for e, k in path])

    runs, order = [], []                                         # each time a tab line is played
    for i, e in enumerate(ids):
        if not i or e != ids[i - 1] + 1 or ev[e]["line"] != ev[ids[i - 1]]["line"] or e - 1 in ends:
            order.append(ev[e]["line"])
        runs.append(len(order) - 1)

    on_step("the rhythm")
    col0 = np.median([ev[e]["col"] for e in ids if ev[e]["first"]])
    first = [i for i, e in enumerate(ids) if ev[e]["first"]]
    down = [ev[ids[i]]["col"] <= col0 + 1 for i in first]
    if sum(down) > 3:
        t = np.maximum.accumulate(_mend([obs[e] for e in ids], t, np.array(first)[down]))
    readings = [meter] if meter else None
    for again in range(2):
        bars, D = _downbeats(t[first], down)
        bars, steady = _even(bars)
        while bars[0] > t[0] + .1 * D:
            bars = np.r_[bars[0] - D, bars]
        while bars[-1] < t[-1] + .05 * D:
            bars = np.r_[bars, bars[-1] + (bars[-1] - bars[-2])]
        if not readings:                                         # beats a bar: what the tempo allows, then what suits the rhythm
            bpm, cands = find_tempo(_flux(x))
            m = [D * b / 60 for b in [bpm] + cands]
            readings = list(dict.fromkeys(int(round(q)) for q in m if 2 <= round(q) <= 12 and abs(q - round(q)) < .12)) or [4]
        frac = np.interp(t, bars, np.arange(len(bars)))
        # Every time a tab bar is played it has the same rhythm, so let the repeats vote.
        groups = {}
        for i, e in enumerate(ids):
            groups.setdefault((ev[e]["line"], ev[e]["bar"]), {}).setdefault(runs[i], []).append(i)
        rel = np.zeros(len(t))
        for plays in groups.values():
            size = max(map(len, plays.values()))
            at = {r: np.floor(frac[q[0]] + .08) for r, q in plays.items()}
            mid = np.median([frac[q] - at[r] for r, q in plays.items() if len(q) == size], 0)
            for r, q in plays.items():
                rel[q] = at[r] + mid[:len(q)]
        heard = np.array([obs[e][min(obs.shape[1] - 1, int(round(q * FPS)))] for e, q in zip(ids, t)])
        tried = {m: _quantise(rel * m, D / m, np.where(heard < .35, .1, 1.)) for m in readings}
        meter = min(readings, key=lambda m: tried[m][2])
        others = [m for m in readings if m != meter and tried[m][2] < 2.5 * tried[meter][2]] if not again else others
        readings = [meter]
        pos, split, _ = tried[meter]
        n = meter * GRID
        if not again:                                            # now the rhythm is known, listen once more
            grid = np.interp(pos / n, np.arange(len(bars)), bars)
            t = _tighten([obs[e] for e in ids], t, np.diff(grid))
            t = np.array([snd.settle(q, ev[e]["soft"]) for q, e in zip(t, ids)])
    while pos[-1] // n >= len(bars) - 1:
        bars = np.r_[bars, bars[-1] + (bars[-1] - bars[-2])]
    grid = np.interp(pos / n, np.arange(len(bars)), bars)
    got = np.array([obs[e][min(obs.shape[1] - 1, int(round(q * FPS)))] for e, q in zip(ids, t)])
    events = [dict(line=ev[e]["line"], bar=ev[e]["bar"], i=ev[e]["i"], run=r, notes=ev[e]["notes"], t=round(float(q), 4),
                   step=int(p), off_ms=round(float(q - g) * 1000), score=round(float(c), 2))
              for e, r, q, p, g, c in zip(ids, runs, t, pos, grid, got)]
    return dict(tab=tab, events=events, order=order, bar_times=[round(float(b), 4) for b in bars], steady=steady, meter=meter,
                splits=sorted({int(d) for d in split}), other_meters=others, tuning=use, best_tuning=best, duration=round(len(x) / SR, 2), match=round(float(score[use]), 2),
                chance=round(chance, 2), fit=round(float(got.mean()), 2))


# ---------------------------------------------------------------- where the tab and the recording disagree
def _growth(x, t, m, gap=1.):
    """Loudness of a pitch's own fundamental after `t`, in dB below the loudest thing there, and how many dB it grew.

    `gap` is the time to the next note, which the look should not run into.
    """
    size = int(np.clip(gap * SR, max(2048, 10 * SR / (440 * 2 ** ((m - 69) / 12))), 8192))
    f0, f = 440 * 2 ** ((m - 69) / 12), np.fft.rfftfreq(32768, 1 / SR)
    k = np.flatnonzero((f > f0 * .975) & (f < f0 * 1.025))
    out = []
    for a in (int((t + .02) * SR), int(t * SR) - size):
        q = np.zeros(size)
        z = x[max(0, a):max(0, a + size)]
        q[max(0, -a):max(0, -a) + len(z)] = z
        M = np.abs(np.fft.rfft(q * np.hanning(size), 32768)) + 1e-6
        i = int(M[k].argmax())
        out.append((M[k][i], M.max(), 0 < i < len(k) - 1))
    (now, top, peak), (was, _, _) = out
    return (20 * np.log10(now / top), 20 * np.log10(now / was)) if peak else (-99., -99.)


def compare(x, a):
    """{'weak': tab notes the recording does not show, 'extra': notes it has that the tab does not}.

    Each is judged over every time that bar is played, and kept if most of them agree.
    """
    tun, at = a["tuning"], np.array([e["t"] for e in a["events"]])
    gaps = np.r_[np.diff(at), 1.]
    top = max([12] + [f + OPEN[s] - OPEN[1] for e in a["events"] for s, f, _ in e["notes"]])
    ear = transcribe._Ear(x, float(np.median(gaps)) / 2, tun, frets=top)
    after = np.array([ear.hear(e["t"] + .012) for e in a["events"]])
    before = np.array([ear.hear(e["t"] - ear.W / SR + .004) for e in a["events"]])
    ref = np.median(after.max(1)) + 1e-9
    new = transcribe._started(after / ref, before / ref)
    seen = {}
    for e, r, gap in zip(a["events"], new, gaps):
        have = {OPEN[s] + f + tun for s, f, _ in e["notes"]}
        near = {m for o in a["events"] if 0 < abs(o["t"] - e["t"]) < .12 for m in (OPEN[s] + f + tun for s, f, _ in o["notes"])}
        g = seen.setdefault((e["line"], e["bar"], e["i"]), dict(times=[], weak={}, extra={}))
        g["times"].append(e["t"])
        instead = False
        for i in np.flatnonzero(r >= transcribe.SURE):
            m = int(ear.midi[i])
            if m in have | near or any(m - q in (12, 19, 24, 28, 31) for q in have) or r[i] - transcribe._echo(i, r) < transcribe.MAYBE:
                continue
            level, grew = _growth(x, e["t"], m, gap)
            if level > -16 and grew > 9:
                instead = True
                g["extra"].setdefault(m, []).append(e["t"])
        for s, f, art in e["notes"]:
            m = OPEN[s] + f + tun
            hidden = any(m - q in (12, 19, 24, 28, 31) for q in have)     # an overtone of a lower note covers it
            # A note may still ring from before. Then it only counts as missing if another was struck in its place.
            level, grew = _growth(x, e["t"], m, gap)
            if not art and not hidden and r[m - ear.midi[0]] < transcribe.MAYBE and (level < -22 or (instead and level < -10 and grew < 0)):
                g["weak"].setdefault((s, f), []).append(e["t"])
    weak, extra = [], []
    for (line, bar, i), g in sorted(seen.items()):
        k = len(g["times"])
        weak += [dict(line=line, bar=bar, i=i, string=s, fret=f, times=q, plays=k) for (s, f), q in g["weak"].items() if len(q) > k / 2]
        extra += [dict(line=line, bar=bar, i=i, note=transcribe.name(m), midi=m, times=q, plays=k) for m, q in g["extra"].items() if len(q) > k / 2]
    return dict(weak=weak, extra=extra, between=_between(x, a, ear, ref))


def _between(x, a, ear, ref):
    """Clear notes that start where the tab has nothing."""
    t, tun = np.array([e["t"] for e in a["events"]]), a["tuning"]
    T = np.array(a["bar_times"])
    n = a["meter"] * min(2, max(a["splits"]))
    grid = np.interp(np.arange((len(T) - 1) * n) / n, np.arange(len(T)), T)
    out = []
    for g in grid:
        if not t[0] < g < t[-1] + .5 or np.abs(t - g).min() < .08:
            continue
        r = transcribe._started(ear.hear(g + .012) / ref, ear.hear(g - ear.W / SR + .004) / ref)
        last = {OPEN[s] + f + tun for s, f, _ in a["events"][int(np.searchsorted(t, g)) - 1]["notes"]}
        for i in np.flatnonzero(r >= transcribe.SURE):
            m = int(ear.midi[i])
            if any(m - q in (12, 19, 24, 28, 31) for q in last) or r[i] - transcribe._echo(i, r) < transcribe.MAYBE:
                continue
            level, grew = _growth(x, g, m)
            if level > -16 and grew > 9:
                e = a["events"][int(np.searchsorted(t, g)) - 1]
                out.append(dict(line=e["line"], bar=e["bar"], after=e["i"], note=transcribe.name(m), midi=m, time=round(float(g), 2)))
    return out


def _rhythm(splits):
    names = [q for d, q in ((2, "halves"), (3, "triplets"), (4, "quarters")) if d in splits]
    return "beats split into " + " and ".join(names) if names else "notes on the beat only"


def report(a, found):
    mm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
    T = a["bar_times"]
    D = (T[-1] - T[0]) / (len(T) - 1)
    clear = a["match"] - a["chance"]
    out = [f"{len(a['events'])} notes and chords placed, {mm(a['events'][0]['t'])} to {mm(a['events'][-1]['t'])} of {mm(a['duration'])}",
           f"{60 * a['meter'] / D:.2f} bpm   {a['meter']} beats a bar   {_rhythm(a['splits'])}   "
           + ("steady tempo" if a["steady"] else "the tempo moves"),
           f"Tab lines played: {', '.join(str(k + 1) for k in a['order'])}",
           f"Match {a['match']:.2f}, where a wrong tuning scores {a['chance']:.2f}: "
           + ("clear" if clear > .2 else "WEAK. This may not be the same arrangement" if clear < .1 else "fair, so check it by ear"),
           f"Guitar at {a['tuning']:+d} semitones from standard" if a["tuning"] else "Standard tuning"]
    if a["best_tuning"] != a["tuning"]:
        out.append(f"The recording fits {a['best_tuning']:+d} semitones better. Leave out --tuning to use that.")
    if a["other_meters"]:
        out.append(f"It could also be counted in {' or '.join(map(str, a['other_meters']))}. Use --meter if that is how you feel it.")
    missing = sorted(set(range(len(a["tab"]["lines"]))) - set(a["order"]))
    if missing:
        out.append("Never heard: tab lines " + ", ".join(str(k + 1) for k in missing))
    off = np.abs([e["off_ms"] for e in a["events"]])
    out.append(f"Notes sit {np.median(off):.0f} ms from the written rhythm at the median, {np.percentile(off, 90):.0f} ms at the 90th percentile")
    lost, spans = [e for e in a["events"] if e["score"] < .35], []
    for e in lost:
        if spans and e["t"] - spans[-1][1] < 1:
            spans[-1][1] = e["t"]
        else:
            spans.append([e["t"], e["t"]])
    if lost:
        out.append(f"Almost nothing in the recording to match for {len(lost)} of them, so their place is a guess: near "
                   + ", ".join(mm(p) if q - p < .1 else f"{mm(p)} to {mm(q)}" for p, q in spans[:8]) + (" and more" if len(spans) > 8 else ""))
    times = lambda q: ", ".join(mm(v) for v in q[:4]) + (" and more" if len(q) > 4 else "")
    rows = {}
    for w in found["weak"]:
        rows.setdefault((w["line"], w["bar"], w["i"]), ([], []))[0].append(w)
    for w in found["extra"]:
        rows.setdefault((w["line"], w["bar"], w["i"]), ([], []))[1].append(w)
    if rows or found["between"]:
        out.append("\nWhere they disagree. Bars and notes are counted along each line of the tab, pickup included.")
    for (line, bar, i), (weak, extra) in sorted(rows.items()):
        gone = [f"string {w['string']} fret {w['fret']}" for w in weak]
        here = [w["note"] + _place(w, a, {q["string"] for q in weak}) for w in extra]
        text = f"{' and '.join(here)} in place of {' and '.join(gone)}" if here and gone else \
            f"also has {' and '.join(here)}" if here else f"{' and '.join(gone)} not heard"
        w = (weak + extra)[0]
        out.append(f"   line {line + 1}, bar {bar + 1}, note {i + 1}: {text}   ({times(w['times'])})")
    spot = {}
    for w in found["between"]:
        spot.setdefault((w["line"], w["bar"], w["after"], w["note"] + _place(w, a)), []).append(w["time"])
    for (line, bar, i, note), t in spot.items():
        out.append(f"   line {line + 1}, bar {bar + 1}, after note {i + 1}: {note}, where the tab has nothing   ({times(t)})")
    if not rows and not spot:
        out.append("\nNo clear disagreements between the tab and the recording.")
    out.append("\nThese are measurements. Check each one by ear before changing the tab.")
    return "\n".join(out)


def _place(w, a, free=()):
    """The lowest place on the neck for a note, skipping strings the tab uses at that moment unless they are `free`."""
    e = next((e for e in a["events"] if (e["line"], e["bar"], e["i"]) == (w["line"], w["bar"], w.get("i", -1))), None)
    used = {s for s, _, _ in e["notes"]} - set(free) if e else set()
    at = [(f, s) for s in OPEN if s not in used and 0 <= (f := w["midi"] - a["tuning"] - OPEN[s]) <= 12]
    return " (string {1} fret {0})".format(*min(at)) if at else ""


# ---------------------------------------------------------------- writing the song file
def _name_chord(notes):
    """The major or minor chord that best covers these (string, fret) pairs. Used when the tab names none."""
    v = np.zeros(12)
    for s, f in notes:
        v[(OPEN[s] + f) % 12] += 1
    low = min((OPEN[s] + f for s, f in notes), default=40) % 12
    q = _T @ (v / (v.sum() + 1e-9))
    q[[low, low + 12]] += .1
    return CHORDS[int(q.argmax())]


def _token(notes):
    return "+".join(f"{art}{s}{f}" if f < 10 else f"{art}{s}({f})" for s, f, art in sorted(notes, reverse=True))


def _share(slot):
    """The shortest way to write one step: '50', '50/42' or '50/-/42'."""
    k = [i for i, q in enumerate(slot) if q != "-"]
    d = next(d for d in range(1, len(slot) + 1) if len(slot) % d == 0 and all(i % (len(slot) // d) == 0 for i in k))
    return "/".join(slot[::len(slot) // d])


def song(a, title="Untitled", artist=""):
    """A song file from an alignment: every note from the tab, at the rhythm of the recording."""
    n, lines = a["meter"] * GRID, a["tab"]["lines"]
    per = 1 if a["meter"] > 4 or max(a["splits"]) == 1 else 2       # steps a beat in the song file; the rest share a step
    N = len(a["bar_times"]) - 1
    slot, change, label, shapes = [["-"] * n for _ in range(N)], [[] for _ in range(N)], [None] * N, {}
    played = [[] for _ in range(N)]
    for e in a["events"]:
        b, k = divmod(e["step"], n)
        slot[b][k] = _token(e["notes"])
        played[b] += [(k, s, f) for s, f, _ in e["notes"]]
        if label[b] is None or k == 0:
            label[b] = e["run"]
        bar = lines[e["line"]][e["bar"]]
        cols = [q["col"] for q in bar["events"]]
        for c, name in bar["chords"]:
            if int(np.abs(np.array(cols) - c).argmin()) == e["i"]:
                change[b].append((k, name))
    named = any(change)
    out, now = [], None
    for b in range(N):
        pts = dict(change[b]) if named else {}
        here = now or next((c for q in change[b:] for _, c in q), None) if named else \
            _name_chord([(s, f) for _, s, f in played[b]] or [(6, 0)])
        if 0 not in pts:
            pts[0] = here
        fits = [q for q in (1, 2, 3, 4, 6) if n % q == 0 and all(k % (n // q) == 0 for k in pts)]
        parts = min(fits) if fits else 2 if n % 2 == 0 else 1
        names = []
        for i in range(parts):                                   # the chord in force at each even share of the bar
            edge = i * n // parts if fits else (i + .5) * n / parts
            names.append(pts[max(k for k in pts if k <= edge)])
        now = pts[max(pts)]
        for i, c in enumerate(names):
            try:
                notation.shape(c, shapes)
            except SongError:                                    # an unusual chord: take its frets from the notes played
                fr = {s: f for k, s, f in played[b][::-1] if k * parts // n == i}
                shapes[c] = dict(frets=[fr.get(s, -1) for s in range(6, 0, -1)], fingers=[0] * 6)
        line = slot[b]
        line = [_share(line[i:i + GRID // per]) for i in range(0, n, GRID // per)]
        out.append(dict(chord="|".join(names), play=" ".join(line)))
        label[b] = label[b] if label[b] is not None else label[b - 1]
    parts, form, seen, count, b = {}, [], {}, {}, 0
    while b < N:
        m = b
        while m < N and label[m] == label[b]:
            m += 1
        bars, line = out[b:m], a["order"][label[b]] + 1
        lead = not b and a["events"][0]["step"] >= n / 2         # only a pickup in the first bar
        if lead:
            m, bars, line = 1, out[:1], "pickup"
        key = (line, tuple((q["chord"], q["play"]) for q in bars))
        if key not in seen:
            count[line] = count.get(line, 0) + 1
            seen[key] = ("pickup" if lead else f"line_{line}") + (f"_{count[line]}" if count[line] > 1 else "")
            parts[seen[key]] = bars
        form.append(dict(part=seen[key], title="Pickup" if lead else f"Line {line}"))
        b = m
    T = a["bar_times"]
    d = dict(title=title, artist=artist, meter=a["meter"], steps_per_beat=per,
             tuning=a["tuning"], bpm=round(60 * a["meter"] * N / (T[-1] - T[0]), 4), duration=a["duration"], parts=parts, form=form,
             notes=[] if named else ["The tab names no chords. The chord boxes are guesses from its notes."])
    if a["steady"]:
        d["bar1"] = T[0]
    else:
        d["bar_times"] = T
    if shapes:
        d["shapes"] = shapes
    return d
