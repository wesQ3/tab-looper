"""The song file: loading, checking, laying bars out in order, and starting one from an analysis."""
import json
from pathlib import Path

import numpy as np

from . import notation
from .notation import SongError


class Song:
    def __init__(self, d):
        self.d = d
        self.title = d.get("title") or "Untitled"
        self.beats = int(d.get("meter", 4))
        self.per_beat = int(d.get("steps_per_beat", 2))
        self.slots = self.beats * self.per_beat
        if not 1 <= self.beats <= 12 or not 1 <= self.per_beat <= 4 or self.slots > 16:
            raise SongError("Use 1-12 beats a bar, 1-4 steps a beat and at most 16 steps a bar.")
        self.tuning = int(d.get("tuning", 0))
        self.parts, self.form = {}, []
        for name, bars in (d.get("parts") or {}).items():
            self.parts[name] = [dict(chord=b) if isinstance(b, str) else b for b in bars]
        for i, f in enumerate(d.get("form") or []):
            f = dict(part=f) if isinstance(f, str) else dict(f)
            if f.get("part") not in self.parts:
                raise SongError(f"Form entry {i + 1} uses part {f.get('part')!r}, which is not under \"parts\".")
            a, b = f.get("bars") or (1, len(self.parts[f["part"]]))
            if not 1 <= a <= b <= len(self.parts[f["part"]]):
                raise SongError(f"Form entry {i + 1}: bars {a}-{b} are outside part {f['part']!r}.")
            f.update(bars=(a, b), title=f.get("title") or f["part"].replace("_", " ").capitalize(),
                     level=float(f.get("level", 1)), plain=bool(f.get("plain", False)))
            self.form.append(f)
        if not self.form:
            raise SongError("The song needs \"parts\" and a \"form\" that lists them in order.")
        self._cache = {}
        self.order = [(f, k) for f in self.form for k in range(f["bars"][0] - 1, f["bars"][1])]
        for f, k in self.order:                                  # reads every bar, so mistakes surface here
            self.bar(f["part"], k, f["plain"])
        self.times = self._times()

    @classmethod
    def load(cls, path):
        try:
            return cls(json.loads(Path(path).read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise SongError(f"{path} is not valid JSON: {e}") from e

    def bar(self, part, k, plain=False):
        """(shapes, events) for one bar. `plain` leaves the optional notes out."""
        key = (part, k, plain)
        if key not in self._cache:
            b = self.parts[part][k]
            n = len(b["chord"].split("|"))
            text = (b.get("plain") if plain else b.get("play")) or b.get("play") or b.get("plain") \
                or notation.default_pattern(self.slots, self.beats, n)
            try:
                self._cache[key] = notation.parse(b["chord"], text, self.slots, self.d.get("shapes"), self.d.get("fingers"))
            except SongError as e:
                raise SongError(f"Part {part!r}, bar {k + 1}: {e}") from e
        return self._cache[key]

    def _times(self):
        """Start time in the recording of each bar, plus the end of the last one."""
        n = len(self.order)
        t = [float(v) for v in self.d.get("bar_times") or []]
        if t:
            if any(b <= a for a, b in zip(t, t[1:])):
                raise SongError("\"bar_times\" must keep increasing.")
            step = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else self.beats * 60 / float(self.d["bpm"])
            while len(t) < n + 1:
                t.append(t[-1] + step)
            return t[:n + 1]
        if not self.d.get("bpm"):
            raise SongError("Give \"bpm\" and \"bar1\", or \"bar_times\".")
        step = self.beats * 60 / float(self.d["bpm"])
        return [float(self.d.get("bar1", 0)) + i * step for i in range(n + 1)]

    def page_data(self, guitar=True):
        viz, order = {}, []
        for f, k in self.order:
            key = f"{f['part']}:{int(f['plain'])}:{k}"
            if key not in viz:
                shapes, ev = self.bar(f["part"], k, f["plain"])
                viz[key] = dict(shapes=shapes, n=k + 1, ev=notation.with_fingering(shapes, ev))
            order.append([key, f["title"]])
        d = self.d
        return dict(title=self.title, artist=d.get("artist", ""), notes=d.get("notes", []), theme=d.get("theme", {}),
                    beats=self.beats, perBeat=self.per_beat, order=order, bars=viz, times=[round(t, 4) for t in self.times],
                    duration=d.get("duration"), guitar="guitar.mp3" if guitar else None)


def start_from(a, title="Untitled", artist=""):
    """A first song file from an analysis: measured chords and timing, with the transcribed notes or plain strums to replace."""
    from .analysis import bar_name
    from .transcribe import play_line, steps_per_beat
    found = a.get("notes")
    parts, form, seen, count = {}, [], {}, {}
    for s in a["sections"]:
        lab = s["label"]
        names = [bar_name(c).replace("?", "") for c in a["chords"][s["start"]:s["start"] + s["bars"]]]
        lines = [play_line(ev, c, a["meter"], found["steps"], a["tuning"])
                 for ev, c in zip(found["bars"][s["start"]:s["start"] + s["bars"]], names)] if found else []
        key = (lab, tuple(names), tuple(lines))
        if key not in seen:
            count[lab] = count.get(lab, 0) + 1
            seen[key] = f"part_{lab}" + (str(count[lab]) if count[lab] > 1 else "")
            parts[seen[key]] = [dict(chord=n, play=p) for n, p in zip(names, lines)] if found else [dict(chord=n) for n in names]
        form.append(dict(part=seen[key], title=f"Section {lab}"))
    s0 = a["sections"][0]["start"]
    d = dict(title=title, artist=artist, meter=a["meter"], steps_per_beat=steps_per_beat(a["meter"], found["steps"]) if found else 2, tuning=a["tuning"], bpm=a["bpm"],
             duration=a["duration"], parts=parts, form=form, notes=[])
    t = a["bar_times"][s0:]
    if not a["steady"]:
        d["bar_times"] = t
    else:                                                        # steady tempo: two numbers are enough
        i = np.arange(len(t))
        step, first = np.polyfit(i, t, 1)
        d.update(bpm=round(60 * a["meter"] / step, 4), bar1=round(float(first), 4))
    return d
