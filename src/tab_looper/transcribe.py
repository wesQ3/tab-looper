"""Find which notes start on each step of a recording, and where to play them on the guitar.

For every step, the sound just before it and the sound just after it are each explained as a mix of guitar notes.
Notes that grew are the ones that started there. It works best on one or two guitars. Drums and singing add errors,
and a string played again while it still rings loudly, as in fast strumming, is often missed. `riley.py` is an optional
and better ear, and `place` puts what it hears in the same form.
"""
import importlib.util
import re

import numpy as np
from scipy.optimize import nnls

from . import notation
from .analysis import NOTES, SR

OPEN = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
RATIO = 1.2                                                   # a note must grow this much to count as played
SURE, MAYBE = .30, .20                                       # strength of a new note, where 1 is a typical loud one
# How strong each harmonic is, from mellow to bright. The last suits low strings, whose fundamental is weak.
_TONES = [[1, .5, .1, .02, .03, .03], [1, .9, .5, .3, .2, .1, .1], [1, 1, 1.3, .8, .6, .5, .4, .3, .2],
          [.4, 1, 1, .6, .5, .4, .3, .2, .2]]
_COUNT = {1: [""], 2: ["", "&"], 3: ["", "-2", "-3"], 4: ["", "e", "&", "a"]}


def name(midi):
    return f"{NOTES[midi % 12]}{midi // 12 - 1}"


def midi(text):
    m = re.fullmatch(r"([A-G][b#]?)(\d)", text)
    if not m or m[1] not in NOTES:
        raise ValueError(f"Cannot read note {text!r}")
    return NOTES.index(m[1]) + 12 * (int(m[2]) + 1)


class _Ear:
    def __init__(self, x, step, tuning=0, cents=0., frets=12):
        self.x, self.W = x, int(np.clip(1.1 * step * SR, 2048, 4096))      # a shorter look when steps are close together
        f = np.fft.rfftfreq(8192, 1 / SR)
        self.k = (f > 60) & (f < 2500)
        self.f, self.win = f[self.k], np.hanning(self.W)
        self.midi = np.arange(OPEN[6] + tuning, OPEN[1] + tuning + frets + 1)
        width = SR / self.W * .85
        D = []
        for m in self.midi:
            f0 = 440 * 2 ** ((m - 69 + cents / 100) / 12)
            for tone in _TONES:
                h = np.arange(1, len(tone) + 1)
                at = f0 * h * np.sqrt(1 + 4e-5 * h * h)      # stiff strings sharpen the upper harmonics
                s = (np.array(tone)[:, None] * np.exp(-.5 * ((self.f - at[:, None]) / width) ** 2)).sum(0)
                D.append(s / np.linalg.norm(s))
        self.D = np.array(D).T

    def hear(self, t):
        """Strength of every note in a short look that starts at `t` seconds."""
        a = int(t * SR)
        s = np.zeros(self.W)
        q = self.x[max(0, a):max(0, a + self.W)]
        s[max(0, -a):max(0, -a) + len(q)] = q
        if len(q) < self.W // 4 or np.abs(s).max() < 1e-4:
            return np.zeros(len(self.midi))
        y = np.abs(np.fft.rfft(s * self.win, 8192))[self.k]
        w = 1 / np.sqrt(y + .05 * y.max())                   # lets quiet harmonics count too
        return nnls(self.D * w[:, None], y * w)[0].reshape(-1, len(_TONES)).sum(1)


def levels(x, a, steps=2):
    """How loud each note is just after and just before every step, as (bars, steps, notes), and each note's MIDI number."""
    T, n = np.array(a["bar_times"]), a["meter"] * steps
    ear = _Ear(x, float(np.median(np.diff(T))) / n, a.get("tuning", 0), a.get("tuning_cents", 0.))
    at = [t0 + (t1 - t0) * i / n for t0, t1 in zip(T, T[1:]) for i in range(n)]
    after = np.array([ear.hear(t + .012) for t in at])
    before = np.array([ear.hear(t - ear.W / SR + .004) for t in at])
    ref = np.median(after.max(1)) + 1e-9
    size = (len(T) - 1, n, -1)
    return after.reshape(size) / ref, before.reshape(size) / ref, ear.midi


def _started(after, before):
    return np.where(after > RATIO * before, after - before, 0)


def _vote(R, sections):
    """Average each bar with the same bar of sections that share a name. 'Verse 1' and 'Verse 2' share one."""
    out, groups = R.copy(), {}
    for s in sections:
        groups.setdefault(re.sub(r"\s*\d+$", "", s["label"]), []).append(s)
    for same in groups.values():
        for b in range(max(s["bars"] for s in same)):
            i = [s["start"] + b for s in same if b < s["bars"]]
            out[i] = (R[i] + R[i].mean(0)) / 2
    return out


def _echo(i, r):
    """How much of note i could be a harmonic of a lower note that starts with it."""
    return max((r[i - d] * k for d, k in ((12, .6), (19, .5), (24, .4), (28, .3), (31, .3)) if i >= d), default=0)


def transcribe(x, a, steps=2):
    """Notes for every bar of an analysis: [[{'step', 'notes', 'maybe'}]]. Notes are as they sound, lowest first."""
    if not 1 <= steps <= 4 or a["meter"] * steps > 32:
        raise ValueError("Use 1-4 steps a beat and at most 32 a bar.")
    after, before, notes = levels(x, a, steps)
    R = _vote(_started(after, before), a["sections"])
    bars = []
    for bar in R:
        ev = []
        for k, r in enumerate(bar):
            own = np.array([v - _echo(i, r) for i, v in enumerate(r)])
            sure = [name(m) for m, v in zip(notes, own) if v >= SURE]
            maybe = [name(m) for m, v in zip(notes, own) if MAYBE <= v < SURE]
            if sure or maybe:
                ev.append(dict(step=k, notes=sure, maybe=maybe))
        bars.append(ev)
    return dict(steps=steps, bars=bars)


def has_riley():
    """Is the optional `riley` extra installed?"""
    return all(importlib.util.find_spec(m) for m in ("torch", "safetensors"))


def place(heard, a, steps=2, sure=.5, maybe=.2):
    """What `transcribe` gives, from notes found another way: [(seconds, midi, sureness)]. Each goes to its nearest step."""
    if not 1 <= steps <= 4 or a["meter"] * steps > 32:
        raise ValueError("Use 1-4 steps a beat and at most 32 a bar.")
    T, n, low = np.array(a["bar_times"]), a["meter"] * steps, a.get("tuning", 0)
    last = (len(T) - 1) * n
    at = np.interp(np.arange(last + 1) / n, np.arange(len(T)), T)
    best = {}
    for t, m, v in heard:
        k = int(np.abs(at - t).argmin())
        near = at[min(k + 1, last)] - at[min(k, last - 1)]
        if k < last and abs(at[k] - t) <= near / 2 + 1e-6 and OPEN[6] + low <= m <= OPEN[1] + low + 15 and v >= maybe:
            best[k, m] = max(v, best.get((k, m), 0))
    bars = [[] for _ in T[1:]]
    for k in sorted({k for k, _ in best}):
        here = sorted((m, v) for (q, m), v in best.items() if q == k)
        bars[k // n].append(dict(step=k % n, notes=[name(m) for m, v in here if v >= sure],
                                 maybe=[name(m) for m, v in here if v < sure]))
    return dict(steps=steps, bars=bars)


def report(found, meter):
    lab = _COUNT[found["steps"]]
    out = ["Notes that start on each count, as they sound. '?' marks a close call, which is left out of the song file."]
    for b, ev in enumerate(found["bars"]):
        s = [f"{e['step'] // len(lab) + 1}{lab[e['step'] % len(lab)]}: " + " ".join(e["notes"] + [n + "?" for n in e["maybe"]]) for e in ev]
        out.append(f"  bar {b + 1:<3} " + " | ".join(s))
    return "\n".join(out)


# ---------------------------------------------------------------- where to play them
def fret(notes, shape, tuning=0):
    """[(string, fret)] for notes played together, staying near a chord shape. Notes that cannot fit are dropped."""
    fr = shape["fr"]
    held = [f for f in fr if f > 0]
    hand = min(held) if held else 1
    want = sorted((m - tuning for m in notes), reverse=True)[:6]

    def cost(s, f):
        return 0 if fr[6 - s] == f else 1 + .1 * f if f == 0 else 2 + .5 * abs(f - hand)

    best = (1e9, [])

    def place(i, used, spent, picked):
        nonlocal best
        if spent >= best[0]:
            return
        if i == len(want):
            best = (spent, picked)
            return
        for s in range(1, 7):
            f = want[i] - OPEN[s]
            if s <= used or not 0 <= f <= 15:                # lower notes go on lower strings
                continue
            down = [q for _, q in picked + [(s, f)] if q > 0]
            if down and max(down) - min(down) > 3:
                continue
            place(i + 1, s, spent + cost(s, f), picked + [(s, f)])
        place(i + 1, used, spent + 30, picked)

    place(0, 0, 0, [])
    return best[1][::-1]


def play_line(ev, chord, meter, steps, tuning=0, custom=None):
    """One bar of the song file's notation. Pairs of steps share a slot when the bar would be crowded."""
    n, names = meter * steps, chord.split("|")
    slot = ["-"] * n
    for e in ev:
        sh = notation.shape(names[e["step"] * len(names) // n], custom)
        at = fret([midi(q) for q in e["notes"]], sh, tuning)
        if at:
            slot[e["step"]] = "+".join(f"{s}{f}" if f < 10 else f"{s}({f})" for s, f in at)
    if steps % 2 == 0 and n > 8:
        slot = [a if b == "-" else f"{a}/{b}" for a, b in zip(slot[::2], slot[1::2])]
    return " ".join(slot)


def steps_per_beat(meter, steps):
    return steps // 2 if steps % 2 == 0 and meter * steps > 8 else steps
