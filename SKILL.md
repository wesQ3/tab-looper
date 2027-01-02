---
name: tab-looper
description: Use when the user wants a practice looper, chord and section analysis, or a synced guitar arrangement page for a song recording they provide.
---

# Tab looper

Turns a recording the user attaches into a practice page: chord boxes and tab that follow the song, short loops, slow playback and an optional guitar track. The package is in `src/tab_looper`. Run it in place, with SKILL below standing for this folder:

    uv run --project SKILL tab-looper --help

It needs ffmpeg and [uv](https://docs.astral.sh/uv/), which fetches the rest. Without uv, use `PYTHONPATH=SKILL/src python3 -m tab_looper` with numpy and scipy installed. That works without numba too, but the guitar track is much slower.

## With a tab

If the user has a text tab, or can paste one, start here. It beats transcription by a wide margin.

1. Run `align FILE tab.txt -o song.json --report report.txt`.
2. Judge the report. `Match` should read clear. The lines played should make sense as a song form; if not, set `--form`. Close fits between similar lines can be wrong, so confirm the form with the user.
3. Tell the user where the tab and the recording disagree. Ask which to follow. Do not change the tab's notes unasked.
4. Go on from step 5 below.

## Without a tab

1. **Measure.** Ask for the audio file if none is attached. Run `analyse FILE --tuning N -o analysis.json`. If the guitar's tuning is unknown, use 0 and say so.
2. **Judge the report before building.**
   - Look at the other tempo readings. Slow songs often read as double time; use `--bpm`.
   - Beat 1 confidence below about 1.3x is a guess. Try the other beats with `--bar1`, and prefer the one where chord changes fall on bar lines.
   - Give sections their real names with `--sections`. If the user or a published chart names the chords, compare them. Where they disagree with a `?` bar, prefer the chart; otherwise tell the user.
3. **Transcribe** with `transcribe FILE analysis.json`. The optional Riley network is much better, above all on strumming: `uv run --project SKILL --extra riley tab-looper transcribe ...`. Ask the user first, because it installs PyTorch (over 1 GB) and downloads 99 MB of weights once. Notes marked `?` are close calls and are left out of the song file. Tell the user this is a draft to check by ear.
4. **Start the song file** with `new`, then edit the parts: fix chord names the notes contradict, and choose comfortable strings and fingers. `docs/song-format.md` has the notation. Let the measurements shape the part: accents tell you where the backbeat is, `level_db` tells you which sections are loud or bare, and chord timing tells you where a bar splits.
5. **`check`, then `build -o site`.** The first bar of the form must be the bar at `bar1`, and the form must follow the recording bar for bar.
6. **Test it** in a browser with the user's file: load it, choose Both, loop two bars, and compare `looper.state().guitar` with `looper.state().song`. They should agree within 0.035 s. Look at it at phone width too.
7. **Deliver.** Publish `index.html` and `guitar.mp3` together as an artifact. The page plays the listener's own copy from their device.

## Limits to respect

- Report what was measured, and name the close calls. The analysis is software, not a listener.
- Chords come out as major or minor only.
