"""Build the practice page: one HTML file, plus guitar.mp3 when the guitar is on."""
import html
import json
import re
from pathlib import Path

from . import audio, synth

THEME = dict(ground="#2b1d2e", card="#3b2a3f", line="#8f7d93", ink="#f3e9ee", dim="#c9b8c8", accent="#ff7352", now="#93dbd3",
             lit="#f3e8e6", litLine="#8b7a8d", litDim="#6d5b70", litAccent="#cf3d1c", litNow="#17766f", tabLit="#46324b",
             font="Fira Sans, system-ui, sans-serif", scheme="dark",
             fontUrl="https://fonts.googleapis.com/css2?family=Fira+Sans:wght@400;500;600;700&display=swap")
_OK = {"font": r"[\w ,\-]+", "scheme": r"dark|light", "fontUrl": r"(https://[^\s\"'<>]+)?"}


def _theme(over):
    t = dict(THEME)
    for k, v in (over or {}).items():
        if k not in t:
            raise ValueError(f"Unknown theme key {k!r}. Use one of: {', '.join(t)}")
        if not re.fullmatch(_OK.get(k, r"#[0-9a-fA-F]{3,8}"), str(v)):
            raise ValueError(f"Theme {k!r} has a value that is not allowed: {v!r}")
        t[k] = v
    return t


def html_page(song, guitar=True):
    web = Path(__file__).parent / "web"
    d = song.page_data(guitar)
    t = d["theme"] = _theme(d["theme"])
    by = f" by {d['artist']}" if d["artist"] else ""
    search = (f"A practice looper for {song.title}{by}. You load your own copy of the song from your device; the page loops "
              "short sections, slows them down and moves chord boxes and tab in time.")
    if guitar:
        search += " A guitar track can play along or alone."
    js = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    fill = dict(TITLE=html.escape(song.title), SEARCH=html.escape(search), SCHEME=t["scheme"],
                VARS=";".join(f"--{k}:{t[k]}" for k in ("ground", "card", "ink", "dim", "accent", "now", "font")),
                CSS=(web / "style.css").read_text("utf-8"),
                FONT=f'<link rel="stylesheet" href="{html.escape(t["fontUrl"])}">\n' if t["fontUrl"] else "",
                DIAGRAM=(web / "diagram.js").read_text("utf-8"), PLAYER=(web / "player.js").read_text("utf-8"), DATA=js)
    return re.sub(r"__([A-Z]+)__", lambda m: fill[m[1]], (web / "page.html").read_text("utf-8"))


def build(song, out, guitar=True):
    """Write the page into folder `out` and return the files written. The recording is never copied in."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "index.html"]
    files[0].write_text(html_page(song, guitar), encoding="utf-8")
    if guitar:
        files.append(out / "guitar.mp3")
        audio.save_mp3(files[1], synth.render_song(song))
    return files
