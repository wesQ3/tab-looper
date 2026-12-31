import json
import shutil
import threading

import numpy as np
import pytest
from scipy.signal import resample_poly

from tab_looper import analysis, cli, demo, notation, page, synth, transcribe
from tab_looper.song import Song, SongError, start_from


def _band(song=None, drift=0.):
    x, T = demo.recording(song or Song(demo.SONG), drift)
    return resample_poly(x.mean(1), 1, 2).astype("f4"), T


@pytest.fixture(scope="module")
def found():
    x, T = _band()
    return analysis.analyse(x), T


def test_steady_tempo_and_bars(found):
    a, T = found
    assert abs(a["bpm"] - 96) < .05 and a["steady"]
    assert np.abs(np.array(a["bar_times"][:32]) - T[:32]).max() < .015


def test_sections_repeat(found):
    a, _ = found
    assert [(s["label"], s["start"]) for s in a["sections"]] == [("A", 0), ("B", 8), ("A", 16), ("B", 24)]


def test_most_chords(found):
    a, _ = found
    want = [b["chord"].split("|")[0] for f, k in Song(demo.SONG).order for b in [demo.SONG["parts"][f["part"]][k]]]
    got = [c[0]["shape"] for c in a["chords"]]
    ok = [w == g for w, g in zip(want, got)]
    assert np.mean(ok) >= .85
    assert all(a["chords"][i][0]["margin"] < .15 for i, o in enumerate(ok) if not o)      # misses are flagged as close


@pytest.mark.parametrize("drift", [.06, .2])
def test_drifting_tempo(drift):
    x, T = _band(drift=drift)
    a = analysis.analyse(x)
    assert not a["steady"]
    assert np.abs(np.array(a["bar_times"][:32]) - T[:32]).max() < .03
    assert "bar_times" in start_from(a)


def test_waltz_and_tuning():
    d = dict(title="w", meter=3, bpm=110, bar1=3, tuning=-2, parts=dict(a=["G", "Em", "C", "D"], b=["Am", "C", "G", "G"]),
             form=["a", "a", "b", "b", "a", "a"])
    x, T = _band(Song(d))
    a = analysis.analyse(x, meter=3, tuning=-2)
    assert abs(a["bar_times"][0] - T[0]) < .02
    assert a["key"].startswith("F major")                           # G shapes sounding a whole step lower
    assert a["chords"][3][0]["shape"] == "D" and a["chords"][3][0]["chord"] == "C"


def test_start_file_round_trip(found):
    a, _ = found
    s = Song(json.loads(json.dumps(start_from(a, "T"))))
    assert len(s.order) == len(a["bar_times"]) - 1 and abs(s.times[0] - a["bar_times"][0]) < .01


def _notes_right(song, x, sections):
    """Share of found notes that were played, and share of played notes that were found."""
    a = dict(bar_times=song.times, meter=song.beats, tuning=song.tuning, sections=sections)
    found = transcribe.transcribe(x, a, song.per_beat)
    hit = got = want = 0
    for (f, k), bar in zip(song.order, found["bars"]):
        played = {(e["t"], synth.OPEN[n["s"]] + n["f"] + song.tuning) for e in song.bar(f["part"], k, f["plain"])[1] for n in e["notes"]}
        heard = {(e["step"], transcribe.midi(n)) for e in bar for n in e["notes"]}
        hit, got, want = hit + len(played & heard), got + len(heard), want + len(played)
    return hit / got, hit / want


def test_transcribes_a_picked_guitar():
    s = Song(dict(title="t", meter=6, steps_per_beat=1, bpm=170, bar1=.5, tuning=-2, form=["a", "a"], parts=dict(a=[
        dict(chord="Am", play="50+21 - 32 53+42 - 10"), dict(chord="G", play="63+30 - 20 42 - 32"),
        dict(chord="E", play="60+42 - 31 20 - 32"), dict(chord="Am", play="50+42 53 52 50 - -")])))
    g = synth.render_song(s).mean(1)
    x = resample_poly(np.concatenate([np.zeros(synth.SR // 2), g]), 1, 2).astype("f4")
    right, complete = _notes_right(s, x, [dict(label="A 1", start=0, bars=4), dict(label="A 2", start=4, bars=4)])
    assert right > .85 and complete > .85


def test_transcribes_through_a_band():
    x, _ = _band()
    right, complete = _notes_right(Song(demo.SONG), x, [dict(label="A", start=0, bars=32)])
    assert right > .8 and complete > .45                            # strums over ringing strings are often missed


def test_fretting_and_song_line():
    m = transcribe.midi
    assert transcribe.name(m("F#3")) == "F#3" and m("E2") == 40
    assert transcribe.fret([m("A2"), m("E3"), m("C4")], notation.shape("Am")) == [(5, 0), (4, 2), (2, 1)]
    assert transcribe.fret([m("G2")], notation.shape("G"), tuning=-2) == [(5, 0)]        # the open A string, tuned down
    many = transcribe.fret([40, 41, 42, 43, 44, 45, 46], notation.shape("E"))
    assert len({s for s, _ in many}) == len(many)
    ev = [dict(step=0, notes=["A2", "C4"], maybe=["E5"]), dict(step=9, notes=["F4"], maybe=[])]
    line = transcribe.play_line(ev, "Am|C", 6, 2)
    assert line == "50+21 - - - -/11 -"
    assert len(notation.parse("Am|C", line, 6)[1]) == 2


def test_notation():
    sh, ev = notation.parse("Am|C", "50+10 42 32 20*/h21* D@23* - r X")
    assert [s["name"] for s in sh] == ["Am", "C"]
    assert ev[3]["notes"][0]["opt"] and ev[4]["t"] == 3.5 and ev[4]["notes"][0]["art"] == "h"
    strum = ev[5]
    assert strum["si"] == 1 and [n["s"] for n in strum["notes"]] == [5, 4, 3, 2, 1] and strum["notes"][3]["f"] == 3
    assert notation.with_fingering(sh, ev)[5]["ov"]["2"]["opt"]
    assert notation.parse("G", "21* 13 - - - - - -")[1][0]["notes"][0]["fg"] == 1
    assert notation.parse("Am", "5(12) - - - - - - -")[1][0]["notes"][0]["f"] == 12


@pytest.mark.parametrize("name,frets", [("Bb", [-1, 1, 3, 3, 3, 1]), ("F#m", [2, 4, 4, 2, 2, 2]), ("F", [1, 3, 3, 2, 1, 1]), ("Cm", [-1, 3, 5, 5, 4, 3])])
def test_barre_shapes(name, frets):
    assert notation.shape(name)["fr"] == frets


def test_every_built_in_shape_fingers_what_it_frets():
    for name in notation._OPEN:
        s = notation.shape(name)
        assert all((f > 0) == (g > 0) for f, g in zip(s["fr"], s["fg"])), name


@pytest.mark.parametrize("change,says", [
    (dict(form=["nope"]), "nope"), (dict(parts=dict(a=[dict(chord="Am", play="50 42")]), form=["a"]), "bar 1"),
    (dict(parts=dict(a=["Hx"]), form=["a"]), "Unknown chord"), (dict(form=[dict(part="verse", bars=[1, 9])]), "outside"),
    (dict(bpm=None), "bpm")])
def test_mistakes_are_explained(change, says):
    with pytest.raises(SongError, match=says):
        Song({**demo.SONG, **change})


def test_guitar_is_in_tune():
    for s, f in ((6, 0), (4, 2), (1, 3)):
        g = synth.Guitar(2.5, -2)
        g.note(.05, s, f)
        x = g.render()[:, 0][int(.3 * synth.SR):int(2.2 * synth.SR)]
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 2 ** 20))
        hz = np.fft.rfftfreq(2 ** 20, 1 / synth.SR)
        want = 440 * 2 ** ((synth.OPEN[s] + f - 2 - 69) / 12)
        k = (hz > want * .97) & (hz < want * 1.03)
        assert abs(1200 * np.log2(hz[k][X[k].argmax()] / want)) < 5


def test_page_escapes_text():
    d = {**demo.SONG, "title": "</script><b>x", "notes": ["<img src=x onerror=alert(1)>"]}
    h = page.html_page(Song(d))
    assert "</script><b>" not in h and "<img" not in h
    with pytest.raises(ValueError):
        page.html_page(Song({**demo.SONG, "theme": {"ink": "red;}</style>"}}))


def test_cli(tmp_path, capsys):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    p = str(tmp_path)
    assert cli.main(["demo", p]) == 0
    assert cli.main(["analyse", p + "/recording.mp3", "-o", p + "/a.json", "--sections", "Verse:1-8,Chorus:9-16"]) == 0
    assert cli.main(["transcribe", p + "/recording.mp3", p + "/a.json"]) == 0
    assert "bar 1 " in capsys.readouterr().out
    assert cli.main(["new", p + "/a.json", "-o", p + "/s.json"]) == 0
    assert "play" in Song.load(p + "/s.json").d["parts"]["part_Verse"][0]
    assert cli.main(["new", p + "/a.json", "-o", p + "/s.json"]) == 1          # will not overwrite
    assert cli.main(["check", p + "/s.json"]) == 0
    assert cli.main(["build", p + "/s.json", "-o", p + "/site"]) == 0
    assert (tmp_path / "site/guitar.mp3").stat().st_size > 1e5
    assert cli.main(["check", p + "/missing.json"]) == 1


def test_browser(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    exe = next((shutil.which(n) for n in ("google-chrome", "chromium", "chromium-browser") if shutil.which(n)), None)
    if not exe or not shutil.which("ffmpeg"):
        pytest.skip("needs Chrome and ffmpeg")
    cli.main(["demo", str(tmp_path)])
    page.build(Song.load(tmp_path / "song.json"), tmp_path / "site")
    page.build(Song.load(tmp_path / "song.json"), tmp_path / "bare", guitar=False)
    srv = cli.server(tmp_path)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/"
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, args=["--autoplay-policy=no-user-gesture-required", "--no-sandbox"])
        g = b.new_page(viewport=dict(width=390, height=844))
        errors = []
        g.on("pageerror", lambda e: errors.append(str(e)))
        st = lambda: g.evaluate("looper.state()")
        g.goto(url + "site/")
        g.click("#play")
        g.wait_for_timeout(800)
        assert st()["playing"] and st()["time"] > .2
        g.set_input_files("#song", str(tmp_path / "recording.mp3"))
        g.wait_for_function("looper.state().loaded")
        g.click("#source-both")
        g.select_option("#pick", "8")
        g.click("#len-1")
        g.click("#play")
        g.wait_for_timeout(1200)
        s = st()
        assert s["bar"] == 8 and abs(s["guitar"] - s["song"]) < .05
        g.wait_for_timeout(2500)
        assert st()["bar"] == 8 and st()["playing"]                             # still inside the one-bar loop
        assert g.evaluate("document.documentElement.scrollWidth") <= 390
        g.goto(url + "bare/")
        assert g.is_disabled("#play") and not g.query_selector("#source-both")
        g.click("#bf")
        assert "bar 2 of" in g.inner_text("#pos")
        g.set_input_files("#song", str(tmp_path / "recording.mp3"))
        g.wait_for_function("looper.state().loaded")
        g.click("#play")
        g.wait_for_timeout(600)
        assert st()["bar"] == 1 and st()["playing"]
        b.close()
    srv.shutdown()
    assert not errors
