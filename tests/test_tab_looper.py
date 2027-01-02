import hashlib
import json
import os
import pickle
import shutil
import threading

import numpy as np
import pytest
from scipy.signal import resample_poly

from tab_looper import align, analysis, cli, demo, notation, page, synth, tabtext, transcribe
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
    return _share(song, transcribe.transcribe(x, a, song.per_beat))


def _share(song, found):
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


def test_places_heard_notes_on_steps():
    a = dict(bar_times=[1., 3., 5.], meter=4, tuning=-2)
    heard = [(.97, 45, .9), (1.02, 45, .6), (1.26, 50, .3), (1.24, 57, .8), (2.98, 52, .9), (4.7, 52, .1), (1., 37, .9), (1., 90, .9),
             (.5, 45, .9), (5.01, 45, .9), (7., 45, .9)]                   # the last six are faint, off the guitar or off the song
    b = transcribe.place(heard, a, 2)["bars"]
    assert b == [[dict(step=0, notes=["A2"], maybe=[]), dict(step=1, notes=["A3"], maybe=["D3"])], [dict(step=0, notes=["E3"], maybe=[])]]
    assert transcribe.place([], a, 2)["bars"] == [[], []]
    with pytest.raises(ValueError):
        transcribe.place([], a, 5)


def test_riley_must_be_installed_to_be_chosen(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.json").write_text("{}")
    monkeypatch.setattr(transcribe, "has_riley", lambda: False)
    assert cli.main(["transcribe", "x.mp3", str(tmp_path / "a.json"), "--method", "riley"]) == 1
    assert ".[riley]" in capsys.readouterr().err


@pytest.fixture
def riley():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from tab_looper import riley
    return riley


def _published(riley, path, extra=None):
    """A file like the published one, with made-up numbers: a pickle that also holds numpy arrays and parts we do not use."""
    import torch
    sd = riley.Net().state_dict()
    sd["logmel_extractor.melW"] = sd.pop("mel") + 1
    sd["frame_model.fc.weight"] = torch.zeros(3)
    torch.save(dict(model=sd, iteration=1, sampler=extra or dict(order=np.arange(4), seen=np.zeros(2, "f4"))), path)


class _Trap:
    """Makes a folder when a careless loader opens it."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_riley_converts_without_running_code(riley, tmp_path):
    import torch
    _published(riley, tmp_path / "ok.pth")
    riley.convert(tmp_path / "ok.pth", tmp_path / "ok.safetensors")
    assert riley.load(tmp_path / "ok.safetensors").mel.min() == 1
    _published(riley, tmp_path / "bad.pth", _Trap(str(tmp_path / "ran")))
    with pytest.raises(pickle.UnpicklingError):
        riley.convert(tmp_path / "bad.pth", tmp_path / "bad.safetensors")
    assert not (tmp_path / "ran").exists() and sorted(p.name for p in tmp_path.iterdir()) == ["bad.pth", "ok.pth", "ok.safetensors"]
    torch.load(tmp_path / "bad.pth", weights_only=False)
    assert (tmp_path / "ran").exists()                              # so the trap does work


def test_riley_downloads_once_and_keeps_no_pickle(riley, tmp_path, monkeypatch, capsys):
    _published(riley, tmp_path / "site.pth")
    monkeypatch.setenv("TAB_LOOPER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(riley, "URL", (tmp_path / "site.pth").as_uri())
    with pytest.raises(RuntimeError, match="not the expected file"):
        riley.weights()
    assert not list((tmp_path / "cache").iterdir())
    monkeypatch.setattr(riley, "SHA256", hashlib.sha256((tmp_path / "site.pth").read_bytes()).hexdigest())
    kept = riley.weights()
    assert [p.name for p in (tmp_path / "cache").iterdir()] == [kept.name]
    (tmp_path / "site.pth").unlink()
    capsys.readouterr()
    assert riley.weights() == kept and not capsys.readouterr().err    # no second download
    kept.write_bytes(b"cut short")
    with pytest.raises(RuntimeError, match="damaged"):
        riley.load()
    kept.unlink()
    with pytest.raises(RuntimeError, match="--method built-in"):
        riley.weights()


def test_riley_places_peaks_between_frames(riley):
    P = np.zeros((40, 88), "f4")
    P[9:14, 45 - riley.LOW] = [.1, .5, .9, .7, .2]                    # leans late
    P[20:25, 50 - riley.LOW] = [.02, .04, .06, .04, .02]              # too faint
    (t, m, v), = riley.peaks(P)
    assert m == 45 and .11 < t < .115 and v == pytest.approx(.9)


@pytest.mark.parametrize("seconds", [3, 10, 10.5, 27])
def test_riley_covers_the_whole_recording(riley, seconds):
    """Each frame must come from the right moment, however the recording is cut into ten-second looks."""
    import torch
    x = np.arange(int(seconds * riley.SR), dtype="f4")
    net = lambda q: (q[:, ::160] / riley.SR)[:, :, None].expand(-1, -1, 88)[:, [*range(1000), 999]]
    got = riley.starts(x, net)[:int(seconds * 100), 0]
    assert np.allclose(got, np.arange(len(got)) / 100, atol=1e-3)


@pytest.mark.parametrize("cents", [0, 45])
def test_riley_hears_strums(riley, cents):
    """Runs only where the weights have been downloaded, so that tests never fetch them."""
    if not (riley.folder() / riley.FILE).exists():
        pytest.skip("needs the Riley weights")
    s = Song(dict(demo.SONG, bar1=.5, form=demo.SONG["form"][1:3]))
    g = np.concatenate([np.zeros(synth.SR // 2), synth.render_song(s).mean(1)])
    speed = 2 ** (cents / 1200)
    x = resample_poly(g, 160, round(441 * speed)).astype("f4")
    a = dict(bar_times=[t * 441 / round(441 * speed) for t in s.times], meter=4)
    found = transcribe.place(riley.listen(x, cents), a, 2)
    right, complete = _share(s, found)
    assert right > .85 and complete > .85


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


PICKED = dict(title="t", meter=4, steps_per_beat=2, bpm=100, bar1=1.2, tuning=-1, form=["a", "a", "b", "a"], parts=dict(
    a=[dict(chord="Em", play="60 42 s44 30 20 30 44 30"), dict(chord="C", play="53 42 30 21 30 42 20/h21 30"),
       dict(chord="G", play="63 - 40 30 23 - 30 20"), dict(chord="D", play="40 32 23 12 23 32 40 -")],
    b=[dict(chord="Am", play="50 42 32 21 10 21 32 42"), dict(chord="C", play="53 - 30+21 - 42 30 21 10"),
       dict(chord="Am", play="50+10 - 32 21 50 - 42 32"), dict(chord="E", play="60 42 31 20 10 - 31 -")]))


def _tab(song, names=("e", "B", "G", "D", "A", "E")):
    """The song's parts as a plain text tab. Like most tabs, it does not show the rhythm: notes are evenly spaced."""
    out = []
    for part, bars in song.parts.items():
        rows, head = [n + "|" for n in names], "  "
        for k, b in enumerate(bars):
            head = head.ljust(len(rows[0]) + 1) + b["chord"]
            rows = [r + "-" for r in rows]
            for e in song.bar(part, k)[1]:
                cell = {n["s"]: {"h": "h", "s": "/"}.get(n["art"], "-") + str(n["f"]) for n in e["notes"]}
                wide = max(map(len, cell.values()), default=2)
                rows = [r + cell.get(s, "").rjust(wide, "-") + "-" for s, r in enumerate(rows, 1)]
            rows = [r + "|" for r in rows]
        out += [head] + rows + [""]
    return "\n".join(out)


def _picked(drift=0.):
    s = Song(PICKED)
    T = np.array(s.times)
    s.times = [float(t) for t in T + drift * np.sin(2 * np.pi * (T - T[0]) / 25)]
    g = synth.render_song(s).mean(1)
    x = np.concatenate([np.zeros(int(s.times[0] * synth.SR)), g])
    return s, resample_poly(x, 1, 2).astype("f4") + np.random.default_rng(1).normal(0, .001, (len(x) + 1) // 2).astype("f4")


def test_reads_a_text_tab():
    t = tabtext.parse(_tab(Song(PICKED)))
    assert [len(q) for q in t["lines"]] == [4, 4] and t["tuning"] == 0
    bar = t["lines"][0][0]
    assert bar["chords"][0][1] == "Em" and [e["notes"] for e in bar["events"][:3]] == [[(6, 0, "")], [(4, 2, "")], [(4, 4, "s")]]
    assert tabtext.parse(_tab(Song(PICKED), ("eb", "Bb", "Gb", "Db", "Ab", "Eb")))["tuning"] == -1
    with pytest.raises(SongError, match="same amount"):
        tabtext.parse(_tab(Song(PICKED), ("e", "B", "G", "D", "A", "D")))
    with pytest.raises(SongError, match="No tab"):
        tabtext.parse("Verse\nAm C G\n")


@pytest.mark.parametrize("drift", [0., .25])
def test_aligns_a_tab(drift):
    s, x = _picked(drift)
    a = align.align(x, _tab(s))
    assert a["tuning"] == -1 and a["order"] == [0, 0, 1, 0] and a["match"] - a["chance"] > .2       # tuning and repeats are found
    assert a["steady"] == (not drift)
    assert np.abs(np.array(a["bar_times"][:16]) - s.times[:16]).max() < .03
    made = Song(json.loads(json.dumps(align.song(a))))
    flat = lambda q: [(round((b + e["t"] / q.slots) * 32), sorted((n["s"], n["f"], n["art"]) for n in e["notes"]))
                      for b, (f, k) in enumerate(q.order) for e in q.bar(f["part"], k)[1]]
    want, got = flat(s), flat(made)
    assert [n for _, n in want] == [n for _, n in got]                            # every note, in order
    assert np.mean([p == q for (p, _), (q, _) in zip(want, got)]) > .97            # and on the right step
    assert [b["chord"] for b in made.parts["line_1"]] == ["Em", "C", "G", "D"]


def test_reports_where_tab_and_recording_differ():
    s, x = _picked()
    clean = align.compare(x, align.align(x, _tab(s)))
    assert not clean["weak"] and not clean["extra"]
    other = json.loads(json.dumps(PICKED))
    other["parts"]["a"][1]["play"] = other["parts"]["a"][1]["play"].replace("53", "50", 1)          # A in the bass, where C was played
    a = align.align(x, _tab(Song(other)))
    found = align.compare(x, a)
    assert [(w["line"], w["bar"], w["i"], w["string"], w["fret"]) for w in found["weak"]] == [(0, 1, 0, 5, 0)]
    assert [(w["line"], w["bar"], w["i"], w["midi"]) for w in found["extra"]] == [(0, 1, 0, 47)]
    assert "B2 (string 5 fret 3) in place of string 5 fret 0" in align.report(a, found)


LEAD = dict(title="t", meter=4, steps_per_beat=1, bpm=104, bar1=1., form=["a", "b"], parts=dict(
    a=[dict(chord="Am", play="2(13)/1(10)/1(12) 1(13)/1(12)/1(10) 2(13)/1(10)/1(12) 1(13)"),
       dict(chord="G", play="1(17)/2(15)/3(14) 2(15)/1(12)/1(13) 1(12)/2(13)/3(12) 4(14)"),
       dict(chord="C", play="3(12)/4(15)/4(14) 4(12)/4(14)/3(14) 3(12) 5(15)"),
       dict(chord="F", play="2(13) 2(15)/2(17)/2(18) 1(15) 1(17)")],
    b=[dict(chord="G", play="2(20)/1(20)/2(18) 1(18)/2(17)/1(17) 1(15)/1(17)/1(18)/1(17) 2(20)/1(17)/2(18)"),
       dict(chord="Am", play="3(10)/39/37 4(10)/48/47 39/37/35 48/47/45"),
       dict(chord="C", play="37/35/33 47/45/43 42 53"), dict(chord="Am", play="50 42 32 21")]))


def _lead():
    s = Song(LEAD)
    g = synth.render_song(s).mean(1)
    return s, resample_poly(np.concatenate([np.zeros(synth.SR), g]), 1, 2).astype("f4")


def _positions(s):
    return [(b + e["t"] / s.slots) for b, (f, k) in enumerate(s.order) for e in s.bar(f["part"], k)[1]]


def test_aligns_triplets_beside_quarters_high_on_the_neck():
    s, x = _lead()
    a = align.align(x, _tab(s), meter=4)
    assert a["order"] == [0, 1] and 3 in a["splits"]
    want, got = _positions(s), [e["step"] / 48 for e in a["events"]]
    assert len(want) == len(got) and np.mean(np.abs(np.array(want) - got) < .01) > .9
    assert not align.compare(x, a)["weak"]                                         # frets above 12 can be checked too
    made = Song(align.song(a, "t"))
    assert np.allclose(_positions(made), got, atol=.001)


def test_keeps_its_place_through_a_bar_the_tab_gets_wrong():
    s, x = _lead()
    wrong = json.loads(json.dumps(LEAD))
    bar = wrong["parts"]["b"][0]
    bar["play"] = bar["play"].replace("1(20)", "1(23)").replace("1(18)", "1(21)").replace("1(17)", "1(20)").replace("1(15)", "1(19)")
    a = align.align(x, _tab(Song(wrong)), meter=4)
    assert np.abs(np.array(a["bar_times"][:8]) - s.times[:8]).max() < .05
    weak = align.compare(x, a)["weak"]
    assert len(weak) >= 4 and {(w["line"], w["bar"]) for w in weak} == {(1, 0)}


def test_mends_a_squeezed_bar():
    beat = np.arange(0, 12.01, .5)                                                # four notes a bar, two seconds each
    obs = [np.exp(-((np.arange(int(14 * align.FPS)) / align.FPS - b) / .03) ** 2) for b in beat]
    t = beat.copy()
    t[9:13] = 8 + np.arange(1, 5) * .1 - 4                                         # bar 3 squashed against its start
    fixed = align._mend(obs, t, np.arange(0, 25, 4))
    assert np.abs(fixed - beat).max() < .05


def test_slide_changes_pitch():
    g = synth.Guitar(2)
    g.note(.1, 4, 2)
    g.note(.8, 4, 4, art="s")
    x = g.render()[:, 0]
    for t, m in ((.4, 52), (1.1, 54)):
        q = x[int(t * synth.SR):int((t + .3) * synth.SR)]
        X, hz = np.abs(np.fft.rfft(q * np.hanning(len(q)), 2 ** 19)), np.fft.rfftfreq(2 ** 19, 1 / synth.SR)
        k = (hz > 150) & (hz < 200)
        assert abs(12 * np.log2(hz[k][X[k].argmax()] / 440) + 69 - m) < .15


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
    assert cli.main(["transcribe", p + "/recording.mp3", p + "/a.json", "--method", "built-in"]) == 0
    assert "bar 1 " in capsys.readouterr().out
    assert cli.main(["new", p + "/a.json", "-o", p + "/s.json"]) == 0
    assert "play" in Song.load(p + "/s.json").d["parts"]["part_Verse"][0]
    assert cli.main(["new", p + "/a.json", "-o", p + "/s.json"]) == 1          # will not overwrite
    assert cli.main(["check", p + "/s.json"]) == 0
    assert cli.main(["build", p + "/s.json", "-o", p + "/site"]) == 0
    assert (tmp_path / "site/guitar.mp3").stat().st_size > 1e5
    assert cli.main(["check", p + "/missing.json"]) == 1
    (tmp_path / "tab.txt").write_text(_tab(Song(demo.SONG)))
    go = ["align", p + "/recording.mp3", p + "/tab.txt", "-o", p + "/b.json"]
    assert cli.main(go + ["--form", "1-2,1,2", "--report", p + "/r.txt"]) == 0
    assert "Tab lines played: 1, 2, 1, 2" in (tmp_path / "r.txt").read_text()
    assert cli.main(go) == 1 and cli.main(go + ["--force", "--form", "9"]) == 1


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
        g.click("#source-guitar")
        g.click("#play")                                                        # pause
        g.click("#count-on")
        g.click("#play")
        g.wait_for_timeout(400)
        s = st()
        assert s["counting"] and s["playing"] and "Count in" in g.inner_text("#pass")
        g.wait_for_function("!looper.state().counting && looper.state().time > 20.1", timeout=6000)
        g.click("#play")
        g.click("#count-off")
        g.click("#rate-up")
        assert st()["rate"] == .5 and "Pass 1 of 3" in g.inner_text("#pass")
        g.click("#play")
        g.wait_for_timeout(1500)
        assert st()["clicked"]                                                  # beats click at slow speeds
        g.wait_for_function("looper.state().rate === .75", timeout=9000)
        g.wait_for_function("looper.state().rate === 1", timeout=9000)
        assert st()["bar"] == 8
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
