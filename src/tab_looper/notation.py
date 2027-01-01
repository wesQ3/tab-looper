"""Chord shapes and the one-line picking notation. See docs/song-format.md."""
import re

_OPEN = {  # frets and fingers, string 6 to string 1; x = not played
    "A": "x02220 001230", "Am": "x02210 002310", "A7": "x02020 002030", "Am7": "x02010 002010",
    "Asus2": "x02200 001200", "Asus4": "x02230 001240", "B7": "x21202 021304",
    "C": "x32010 032010", "Cadd9": "x32030 032040", "C7": "x32310 032410", "Cmaj7": "x32000 032000",
    "D": "xx0232 000132", "Dm": "xx0231 000231", "D7": "xx0212 000213", "Dsus2": "xx0230 000130", "Dsus4": "xx0233 000134",
    "E": "022100 023100", "Em": "022000 023000", "E7": "020100 020100", "Em7": "020000 020000",
    "Fmaj7": "xx3210 003210", "G": "320003 320004", "G7": "320001 320001",
}
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


class SongError(ValueError):
    """Something in the song file needs fixing. The message says where."""


def shape(name, custom=None):
    """{'name', 'fr', 'fg'} for a chord: the song's own shapes, then open shapes, then a barre."""
    if custom and name in custom:
        c = custom[name]
        fr = [-1 if f in ("x", None) else int(f) for f in (c["frets"] if isinstance(c["frets"], list) else list(c["frets"]))]
        fg = [int(f) for f in c.get("fingers", [0] * 6)]
        if len(fr) != 6 or len(fg) != 6:
            raise SongError(f"Shape {name!r} needs six frets and six fingers.")
        return dict(name=c.get("name", name), fr=fr, fg=fg)
    if name in _OPEN:
        a, b = _OPEN[name].split()
        return dict(name=name, fr=[-1 if c == "x" else int(c) for c in a], fg=[int(c) for c in b])
    m = re.fullmatch(r"([A-G])([#b]?)(m?)", name)
    if not m:
        raise SongError(f"Unknown chord {name!r}. Add it under \"shapes\" with its frets and fingers.")
    pc = (_PC[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]]) % 12
    e, a = (pc - 4) % 12, (pc - 9) % 12
    if 0 < e <= (a or 12):
        fr, fg = ([e, e + 2, e + 2, e, e, e], [1, 3, 4, 1, 1, 1]) if m[3] else ([e, e + 2, e + 2, e + 1, e, e], [1, 3, 4, 2, 1, 1])
    else:
        a = a or 12
        fr, fg = ([-1, a, a + 2, a + 2, a + 1, a], [0, 1, 3, 4, 2, 1]) if m[3] else ([-1, a, a + 2, a + 2, a + 2, a], [0, 1, 2, 3, 4, 1])
    return dict(name=name, fr=fr, fg=fg)


_NOTE = re.compile(r"([hpms]?)([1-6])(\d|\(\d{1,2}\))(\*?)")
_STRUM = re.compile(r"([DUdurX])(?:@(.+))?")


def _finger(sh, fingers, s, f):
    if f <= 0:
        return 0
    if sh["fr"][6 - s] == f:
        return sh["fg"][6 - s]
    low = 1 if 0 in sh["fr"] else min([q for q in sh["fr"] if q > 0] or [1])     # where the hand sits
    return (fingers or {}).get(f"{s}:{f}", {1: 1, 2: 2}.get(f - low + 1, 4))


def default_pattern(slots, beats, chords):
    """Used for a bar with no picking written: full strum on each chord, light strum on other beats."""
    per, starts = slots // beats, {round(i * slots / chords) for i in range(chords)}
    return " ".join("D" if i in starts else "d" if i % per == 0 else "-" for i in range(slots))


def parse(chord, text, slots=8, custom=None, fingers=None):
    """Turn one bar of notation into timed events."""
    names = chord.split("|")
    shapes = [shape(n, custom) for n in names]
    toks = text.split()
    if len(toks) != slots:
        raise SongError(f"Bar {chord!r} has {len(toks)} steps but needs {slots}: {text!r}")
    ev = []
    for i, tok in enumerate(toks):
        si = i * len(names) // slots
        sh, name = shapes[si], names[si]
        low = [s for s in range(6, 0, -1) if sh["fr"][6 - s] >= 0]
        sub = tok.split("/")
        for j, q in enumerate(sub):
            if q in ("-", ""):
                continue
            e = dict(t=i + j / len(sub), si=si, kind="pick", acc=False, notes=[])
            m = _STRUM.fullmatch(q)
            if m:
                k = m[1]
                e["kind"] = {"D": "down", "d": "down", "r": "down", "U": "up", "u": "up", "X": "tap"}[k]
                e["acc"] = k in "DU"
                over = {}
                for o in (m[2] or "").split("+"):
                    n = _NOTE.fullmatch(o) if o else None
                    if o and (not n or n[1]):
                        raise SongError(f"Bar {chord!r}: cannot read {o!r} in {q!r}")
                    if n:
                        over[int(n[2])] = (int(n[3].strip("()")), bool(n[4]))
                for s in {"D": low, "d": low[-4:], "r": low[:3], "U": low[-4:][::-1], "u": low[-3:][::-1], "X": []}[k]:
                    f, opt = over.get(s, (sh["fr"][6 - s], False))
                    e["notes"].append(dict(s=s, f=f, opt=opt, art="m" if k == "r" else ""))
            else:
                for part in q.split("+"):
                    n = _NOTE.fullmatch(part)
                    if not n:
                        raise SongError(f"Bar {chord!r}: cannot read {part!r} in {text!r}")
                    e["notes"].append(dict(s=int(n[2]), f=int(n[3].strip("()")), opt=bool(n[4]), art=n[1]))
            for n in e["notes"]:
                n["fg"] = _finger(sh, (fingers or {}).get(name), n["s"], n["f"])
            ev.append(e)
    return shapes, ev


def with_fingering(shapes, ev):
    """Add to each event which strings are away from the plain chord shape at that moment."""
    ov, last = {}, 0
    out = []
    for e in ev:
        if e["si"] != last:
            ov, last = {}, e["si"]
        for n in e["notes"]:
            ov.pop(n["s"], None)
            if n["f"] != shapes[e["si"]]["fr"][6 - n["s"]]:
                ov[n["s"]] = dict(f=n["f"], fg=n["fg"], opt=n["opt"])
        out.append(dict(e, ov={str(k): v for k, v in ov.items()}))
    return out
