"""Command line: align, analyse, transcribe, new, check, build, serve, demo."""
import argparse
import functools
import http.server
import json
import re
import sys
from pathlib import Path


class _Ranged(http.server.SimpleHTTPRequestHandler):
    """Python's own server cannot seek inside audio files. This one can."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        p = Path(self.translate_path(self.path))
        p = p / "index.html" if p.is_dir() else p
        if not p.is_file():
            return self.send_error(404)
        d, a = p.read_bytes(), 0
        b = len(d) - 1
        m = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range", ""))
        if m and int(m[1]) <= b:
            a, b = int(m[1]), min(b, int(m[2] or b))
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", self.guess_type(str(p)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(d)}")
        self.end_headers()
        try:
            self.wfile.write(d[a:b + 1])
        except (BrokenPipeError, ConnectionResetError):
            pass


def server(folder, port=0):
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(_Ranged, directory=str(folder)))


def _sections(text):
    """'Intro:1-16,Verse:17-32' to [(name, start, bars)]"""
    out = []
    for part in text.split(","):
        m = re.fullmatch(r"\s*(.+?)\s*:\s*(\d+)-(\d+)\s*", part)
        if not m or int(m[3]) < int(m[2]):
            raise argparse.ArgumentTypeError(f"cannot read section {part!r}; write it like Verse:17-32")
        out.append((m[1], int(m[2]) - 1, int(m[3]) - int(m[2]) + 1))
    return out


def _form(text):
    """'1,2,1-4' to [1, 2, 1, 2, 3, 4]"""
    out = []
    for part in text.split(","):
        m = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", part)
        if not m or int(m[2] or m[1]) < int(m[1]):
            raise argparse.ArgumentTypeError(f"cannot read {part!r}; write tab lines like 1,2,1-4")
        out += range(int(m[1]), int(m[2] or m[1]) + 1)
    return out


def _write(path, d):
    Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", path)


def main(argv=None):
    p = argparse.ArgumentParser(prog="tab-looper", description="Measure a recording and build a synced practice page.")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("align", help="match a written tab to its recording and start a song file")
    q.add_argument("audio")
    q.add_argument("tab", help="a plain text tab of the same arrangement")
    q.add_argument("-o", "--out", default="song.json")
    q.add_argument("--title", default="Untitled")
    q.add_argument("--artist", default="")
    q.add_argument("--form", type=_form, help="order the tab's lines are played in, as 1,2,1-4 (found for you if left out)")
    q.add_argument("--tuning", type=int, help="guitar in semitones from standard (found for you if left out)")
    q.add_argument("--meter", type=int, choices=range(2, 13), metavar="2-12", help="beats a bar (found for you if left out)")
    q.add_argument("--report", help="also write the comparison to this text file")
    q.add_argument("--force", action="store_true", help="replace the song file if it exists")
    q = sub.add_parser("analyse", aliases=["analyze"], help="measure tempo, bars, chords and sections")
    q.add_argument("audio")
    q.add_argument("-o", "--out", default="analysis.json")
    q.add_argument("--bpm", type=float, help="set the tempo if the guess is half or double")
    q.add_argument("--meter", type=int, default=4, help="beats a bar (default 4)")
    q.add_argument("--bar1", type=float, help="time in seconds of the first beat 1")
    q.add_argument("--tuning", type=int, default=0, help="guitar in semitones from standard: -2 is down a whole step, 3 is capo 3")
    q.add_argument("--sections", type=_sections, help="your own sections, as Intro:1-16,Verse:17-32")
    q = sub.add_parser("transcribe", help="find the notes and add them to an analysis")
    q.add_argument("audio")
    q.add_argument("analysis", help="the file analyse wrote")
    q.add_argument("-o", "--out", help="write here instead of updating the analysis")
    q.add_argument("--steps", type=int, default=2, choices=(1, 2, 3, 4), help="places to listen in each beat (default 2)")
    q.add_argument("--method", default="auto", choices=("auto", "riley", "built-in"),
                   help="how to find the notes: riley, a neural network that needs the riley extra, or built-in (default: riley if installed)")
    q = sub.add_parser("new", help="start a song file from an analysis")
    q.add_argument("analysis")
    q.add_argument("-o", "--out", default="song.json")
    q.add_argument("--title", default="Untitled")
    q.add_argument("--artist", default="")
    q.add_argument("--force", action="store_true", help="replace the song file if it exists")
    q = sub.add_parser("check", help="read a song file and report mistakes")
    q.add_argument("song")
    q = sub.add_parser("build", help="make the practice page")
    q.add_argument("song")
    q.add_argument("-o", "--out", default="site")
    q.add_argument("--no-guitar", action="store_true", help="diagrams only, without the guitar track")
    q = sub.add_parser("serve", help="open a built page on this computer")
    q.add_argument("folder", nargs="?", default="site")
    q.add_argument("--port", type=int, default=8000)
    q = sub.add_parser("demo", help="write an original demo song and recording")
    q.add_argument("folder", nargs="?", default="demo")
    a = p.parse_args(argv)
    try:
        return _run(a) or 0
    except (ValueError, RuntimeError, OSError, KeyError) as e:
        print("Error:", f"missing {e}" if isinstance(e, KeyError) else e, file=sys.stderr)
        return 1


def _run(a):
    from . import audio
    from .song import Song, start_from
    if a.cmd == "align":
        from . import align
        if Path(a.out).exists() and not a.force:
            raise ValueError(f"{a.out} already exists. Add --force to replace it.")
        x = audio.load(a.audio)
        r = align.align(x, Path(a.tab).read_text(encoding="utf-8-sig"), a.tuning, a.meter, a.form,
                        on_step=lambda s: print(f"Finding {s}...", file=sys.stderr))
        text = align.report(r, align.compare(x, r))
        print(text)
        if a.report:
            Path(a.report).write_text(text + "\n", encoding="utf-8")
        d = align.song(r, a.title, a.artist)
        Song(d)
        _write(a.out, d)
    elif a.cmd in ("analyse", "analyze"):
        from . import analysis
        r = analysis.analyse(audio.load(a.audio), a.bpm, a.meter, a.bar1, a.tuning, a.sections,
                             on_step=lambda s: print(f"Measuring {s}...", file=sys.stderr))
        print(analysis.report(r))
        _write(a.out, r)
    elif a.cmd == "transcribe":
        from . import transcribe
        d = json.loads(Path(a.analysis).read_text(encoding="utf-8"))
        if a.method == "riley" and not transcribe.has_riley():
            raise ValueError('The riley extra is not installed. Add it with: uv tool install ".[riley]"')
        if a.method == "built-in" or not transcribe.has_riley():
            print("Listening for notes...", file=sys.stderr)
            d["notes"] = transcribe.transcribe(audio.load(a.audio), d, a.steps)
        else:
            from . import riley
            net = riley.load()
            print("Listening for notes with Riley...", file=sys.stderr)
            d["notes"] = transcribe.place(riley.listen(audio.load(a.audio, riley.SR), d.get("tuning_cents", 0.), net), d, a.steps)
        print(transcribe.report(d["notes"], d["meter"]))
        _write(a.out or a.analysis, d)
    elif a.cmd == "new":
        if Path(a.out).exists() and not a.force:
            raise ValueError(f"{a.out} already exists. Add --force to replace it.")
        d = start_from(json.loads(Path(a.analysis).read_text(encoding="utf-8")), a.title, a.artist)
        Song(d)
        _write(a.out, d)
    elif a.cmd == "check":
        s = Song.load(a.song)
        print(f"{s.title}: {len(s.parts)} parts, {len(s.order)} bars, {s.times[0]:.2f} s to {s.times[-1]:.2f} s. No mistakes found.")
        for name in sorted(set(s.parts) - {f['part'] for f in s.form}):
            print(f"Note: part {name!r} is never used in the form.")
    elif a.cmd == "build":
        from .page import build
        for f in build(Song.load(a.song), a.out, not a.no_guitar):
            print("Wrote", f, f"({f.stat().st_size / 1e6:.2f} MB)")
    elif a.cmd == "serve":
        if not (Path(a.folder) / "index.html").is_file():
            raise ValueError(f"No page in {a.folder!r}. Run build first.")
        s = server(a.folder, a.port)
        print(f"Open http://127.0.0.1:{s.server_port}/ (Ctrl+C to stop)")
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass
    elif a.cmd == "demo":
        from . import demo
        out = Path(a.folder)
        out.mkdir(parents=True, exist_ok=True)
        x, _ = demo.recording()
        audio.save_mp3(out / "recording.mp3", x)
        print("Wrote", out / "recording.mp3")
        _write(out / "song.json", demo.SONG)
