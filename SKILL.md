---
name: tab-looper
description: Use when the user wants a practice looper, chord and section analysis, or a synced guitar arrangement page for a song recording they provide.
---

# Tab looper

Turns a recording the user attaches into a practice page: chord boxes and tab that follow the song, short loops, slow playback and an optional guitar track. The package is in `src/tab_looper`. Run it in place, with SKILL below standing for this folder:

    PYTHONPATH=SKILL/src python3 -m tab_looper --help

It needs ffmpeg, numpy and scipy. Without numba it still works, but the guitar track takes many minutes.

## Steps

1. **Measure.** Ask for the audio file if none is attached. Run `analyse FILE --tuning N -o analysis.json`. If the guitar's tuning is unknown, use 0 and say so.
2. **Judge the report before building.**
   - Look at the other tempo readings. Slow songs often read as double time; use `--bpm`.
   - Beat 1 confidence below about 1.3x is a guess. Try the other beats with `--bar1`, and prefer the one where chord changes fall on bar lines.
   - Give sections their real names with `--sections`. If the user or a published chart names the chords, compare them. Where they disagree with a `?` bar, prefer the chart; otherwise tell the user.
3. **Start the song file** with `new`, then write the parts. `docs/song-format.md` has the notation. Let the measurements shape the part: accents tell you where the backbeat is, `level_db` tells you which sections are loud or bare, and chord timing tells you where a bar splits.
4. **`check`, then `build -o site`.** The first bar of the form must be the bar at `bar1`, and the form must follow the recording bar for bar.
5. **Test it** in a browser with the user's file: load it, choose Both, loop two bars, and compare `looper.state().guitar` with `looper.state().song`. They should agree within 0.035 s. Look at it at phone width too.
6. **Deliver.** Publish `index.html` and `guitar.mp3` together as an artifact. The page plays the listener's own copy from their device.

## Limits to respect

- Report what was measured, and name the close calls. The analysis is software, not a listener.
- Chords come out as major or minor only.
