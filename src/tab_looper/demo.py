"""An original little song, 'Paper Lanterns', with a synthetic band recording to try the tools on."""
import numpy as np

from . import synth
from .song import Song

SONG = {
    "title": "Paper Lanterns", "artist": "", "meter": 4, "steps_per_beat": 2, "tuning": 0, "bpm": 96, "bar1": 3.0,
    "notes": ["Red notes are optional flourishes."],
    "parts": {
        "verse": [
            {"chord": "G", "plain": "63 40 30 20 63 40 30 20", "play": "63 40 30 20 63 40 21*/p20* 30"},
            {"chord": "Em", "plain": "60 42 30 20 60 42 30 20", "play": "60 40*/h42* 30 20 60 42 30 20"},
            {"chord": "C", "plain": "53 42 30 21 53 42 30 21", "play": "53 42 30 23* 53 42 30 21"},
            {"chord": "C|D", "plain": "53 42 30 21 40 32 23 12", "play": "53 42 30 21 40 32 23 10*"}],
        "chorus": [
            {"chord": "C", "play": "D - d u D@23* u d u"}, {"chord": "D", "play": "D - d u D@13* u d u"},
            {"chord": "G", "play": "D - d u X u d u"}, {"chord": "Em", "play": "D - d u D r r 62*"}]},
    "form": [
        {"part": "verse", "title": "Verse 1", "plain": True, "level": 0.9}, {"part": "verse", "title": "Verse 1", "level": 0.9},
        {"part": "chorus", "title": "Chorus 1"}, {"part": "chorus", "title": "Chorus 1"},
        {"part": "verse", "title": "Verse 2"}, {"part": "verse", "title": "Verse 2"},
        {"part": "chorus", "title": "Chorus 2", "level": 1.1}, {"part": "chorus", "title": "Chorus 2", "level": 1.1}],
}


def recording(song=None, drift=0., seed=3):
    """A made-up band playing the song. `drift` seconds of slow push and pull tests tempo tracking."""
    song = song or Song(SONG)
    T = np.array(song.times)
    if drift:
        T = T + drift * np.sin(2 * np.pi * (T - T[0]) / 45)
    song.times = [float(t) for t in T]
    SR = synth.SR
    x = np.zeros((int((T[-1] + 4) * SR), 2))
    g = synth.render_song(song)
    a = int(T[0] * SR)
    x[a:a + len(g)] += g[:len(x) - a]
    r = np.random.default_rng(seed)

    def put(t, y):
        i = int(t * SR)
        x[i:i + len(y)] += y[:max(0, len(x) - i), None]
    q = np.arange(int(.18 * SR)) / SR
    for b, (f, k) in enumerate(song.order):
        full = f["part"] == "chorus"
        shapes, _ = song.bar(f["part"], k, True)
        for s in range(song.slots):
            t = T[b] + s / song.slots * (T[b + 1] - T[b])
            put(t, r.standard_normal(len(q)) * np.exp(-q / .012) * (.10 if full else .05))
            if s % song.per_beat == 0:
                beat = s // song.per_beat
                y = np.sin(2 * np.pi * (52 + 60 * np.exp(-q / .02)) * q) * np.exp(-q / .06) * .5 if beat % 2 == 0 else \
                    r.standard_normal(len(q)) * np.exp(-q / .05) * .28
                put(t, y * (1 if full else .5))
                sh = shapes[s * len(shapes) // song.slots]
                low = next(i for i, fr in enumerate(sh["fr"]) if fr >= 0)
                hz = 440 * 2 ** ((synth.OPEN[6 - low] + sh["fr"][low] + song.tuning - 81) / 12)
                m = np.arange(int(.5 * SR)) / SR
                put(t, sum(np.sin(2 * np.pi * hz * h * m) / h for h in (1, 2, 3, 4)) * np.exp(-m / .25) * (.16 if full else .08))
    return x / np.abs(x).max() * .9, T
