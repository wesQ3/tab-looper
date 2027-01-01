"""Read a plain text guitar tab: six lines of dashes and fret numbers, with chord names above them if there are any."""
import re

from .notation import SongError

_LINE = re.compile(r"^\s*(?:([A-Ga-g][#b]?)\s*)?(?=[|:\-\d])(.*)$")
_BODY = re.compile(r"[-–—|\dhpsbrtxXv/\\~^()=*.:<> ]*")
_CHORD = re.compile(r"\(?[A-G][#b]?(?:maj|min|dim|aug|sus|add|mmaj|m|M|\+|°|[#b]?\d+)*(?:/[A-G][#b]?)?\)?\*?")
_NOTE = re.compile(r"([hps/\\]?)\(?(\d{1,2})")
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_STANDARD = [4, 11, 7, 2, 9, 4]                                # string 1 to string 6


def _row(line):
    """(label, column where the strings start, text) if this looks like one string of tab."""
    m = _LINE.match(line.rstrip())
    if not m or m[2].count("-") < 3 or not _BODY.match(m[2]):
        return None
    body = m[2][:_BODY.match(m[2]).end()]                      # drops remarks after the last bar line
    return m[1], m.start(2), body


def _cells(start, body):
    """[(column, text)] between bar lines."""
    out, at = [], start
    for part in body.split("|"):
        if part.strip(" :*") and "-" in part:
            out.append((at, part))
        at += len(part) + 1
    return out


def _labels(rows):
    """Semitones from standard that the string names ask for. All strings must move together."""
    names = [r[0] for r in rows]
    if None in names:
        return 0
    off = {((_PC[n[0].upper()] + {"#": 1, "b": -1}.get(n[1:], 0)) - s + 6) % 12 - 6 for n, s in zip(names, _STANDARD)}
    if len(off) > 1:
        raise SongError(f"The tab's strings are named {' '.join(names)}, from the top. Only standard tuning, or every string "
                        "moved by the same amount, can be read.")
    return off.pop()


def _events(cells):
    """One bar: [{'col', 'notes': [(string, fret, art)]}]. `art` is h, p or s when the note is not picked."""
    at = {}
    for s, (_, text) in enumerate(cells, 1):
        seen = False
        for m in _NOTE.finditer(text):
            art = {"/": "s", "\\": "s"}.get(m[1], m[1]) if seen else ""
            at.setdefault(m.start(2), []).append((s, int(m[2]), art))
            seen = True
    out = []
    for c in sorted(at):
        wide = out and c - out[-1]["col"] == 1 and max(f for _, f, _ in out[-1]["notes"] + at[c]) > 9
        if wide and not {n[0] for n in out[-1]["notes"]} & {n[0] for n in at[c]}:
            out[-1]["notes"] += at[c]                          # 10 above 9, lined up on the right
        else:
            out.append(dict(col=c, notes=at[c]))
    return out


def parse(text):
    """{'lines': [[bar]], 'tuning': n}. A bar is {'events', 'chords': [(column, name)], 'width'}."""
    raw = text.expandtabs(8).splitlines()
    rows = [_row(q) for q in raw]
    lines, tunings, i, skipped = [], set(), 0, 0
    while i < len(rows):
        if not rows[i]:
            i += 1
            continue
        n = 0
        while i + n < len(rows) and rows[i + n] and n < 6:
            n += 1
        if n < 6:
            skipped += 1
            i += n
            continue
        block = rows[i:i + 6]
        tunings.add(_labels(block))
        cells = [_cells(a, b) for _, a, b in block]
        if len({len(c) for c in cells}) > 1:
            raise SongError(f"Line {i + 1} of the tab: the six strings have different numbers of bars ({', '.join(str(len(c)) for c in cells)}).")
        bars = [dict(events=_events(c), chords=[], width=len(c[0][1]), start=c[0][0]) for c in zip(*cells)]
        above = next((q for q in raw[max(0, i - 2):i][::-1] if q.strip()), "")
        names = list(re.finditer(r"\S+", above))
        if names and all(_CHORD.fullmatch(m[0]) for m in names):
            for m in names:
                b = max((b for b in bars if b["start"] <= m.start() + 1), key=lambda b: b["start"], default=bars[0])
                b["chords"].append((m.start() - b["start"], m[0].strip("()*")))
        if any(b["events"] for b in bars):
            lines.append(bars)
        i += 6
    if not lines:
        raise SongError("No tab was found. It needs six lines of dashes and fret numbers, one for each string, highest string on top."
                        + (" Some groups had fewer than six lines." if skipped else ""))
    if len(tunings) > 1:
        raise SongError("The string names change part of the way through the tab.")
    return dict(lines=lines, tuning=tunings.pop())
