# tab-looper

Measure a recording, find the notes in it, write a guitar arrangement for it, and build a practice page that loops the song in sync with chord boxes and tab.

- **Alignment:** matches a written tab to its recording, finds the rhythm, repeats and tuning, and lists where the two disagree
- **Analysis:** tempo (steady or drifting), bar times, tuning, key, chords, sections, level and groove
- **Transcription:** the notes that start on each step, with a string and fret for each. An [optional neural network](#better-note-finding-optional) finds more of them
- **Notation:** one short line of text per bar, for picking, strumming, hammer-ons, slides, palm mutes and optional flourishes
- **Guitar track:** a plucked-string model plays the arrangement, following the recording's own bar times
- **Practice page:** loops of 1, 2, 4 or 8 bars, 50% to 100% speed or a build-up through 50, 75 and 100%, beat clicks, count-in, section picker, song / guitar / both, and a timing nudge. An arrow marks where your hand is free to change shape

The practice page never contains the recording. Each listener loads their own copy, which plays from their device and is not uploaded.

## Install

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and [ffmpeg](https://ffmpeg.org). From this folder:

    uv tool install .

uv downloads Python if you need it (3.10 or later) and puts `tab-looper` on your PATH.

To run without installing, use `uv run tab-looper` in place of `tab-looper`.

### Better note finding (optional)

    uv tool install ".[riley]"

This adds [Riley](https://huggingface.co/xavriley/midi-transcription-models), a neural network trained on real guitar recordings, which `transcribe` then uses by itself. It hears far more of a strummed part. Without installing, use `uv run --extra riley tab-looper`.

- **Choosing:** `transcribe --method riley` or `--method built-in` picks one. Left out, it is Riley if installed.
- **Size:** it brings in PyTorch, over 1 GB once unpacked. No graphics card is needed.
- **First use** downloads the 99 MB weights, checks them against a known checksum and keeps the 41 MB it needs in `~/.cache/tab-looper` (`TAB_LOOPER_CACHE` changes the folder). After that it works offline.
- **Safety:** the weights are published as a pickle, a format that can run code when opened. They are opened with PyTorch's restricted loader, kept as safetensors, and the pickle is deleted.
- **Privacy:** your recording stays on your computer.

## Try it

    tab-looper demo demo
    tab-looper analyse demo/recording.mp3 -o demo/analysis.json
    tab-looper build demo/song.json -o site
    tab-looper serve site

Open the address it prints, tap **Load the song** and choose `demo/recording.mp3`. The demo song is original to this package.

## If you have a tab

    tab-looper align song.mp3 tab.txt -o song.json --title "My song"
    tab-looper build song.json -o site

This is far more reliable than finding the notes by ear. The tab is plain text, with six lines of dashes and fret numbers, highest string on top. Chord names above the lines are used if they are there. The tab does not need to show the rhythm, because that comes from the recording.

- **Repeats and tuning** are found for you. Check the line `Tab lines played`, and correct it with `--form 1,2,1-4` if it is wrong. `--tuning` and `--meter` can be set too.
- **Beats a bar** can be a judgement call: steady triplets in 4 look the same as eighths in 6. The report names a close second, and `--meter 4` chooses it.
- **Match** compares your tab with the same tab in wrong tunings. If it says WEAK, the recording is probably another arrangement.
- **Where they disagree** lists notes that are missing, added or swapped. Check them by ear. The song file keeps what the tab says, so change it there if you agree with the recording. `--report FILE` saves the list.
- **Guesses** are notes with almost nothing in the recording to match. The report says how many there are and where.

## If you only have the recording

1. **Measure.** `tab-looper analyse song.mp3 --tuning -2 -o analysis.json`
   `--tuning` is your guitar in semitones from standard: `-2` is down a whole step, `3` is capo 3. Chords are then named as the shapes you finger.
2. **Read the report.** Check these by ear:
   - The tempo. Slow songs can read as double time. Set it with `--bpm`.
   - Beat 1. A confidence near 1x means it was a guess. Set it with `--bar1 SECONDS`.
   - The sections. Name them with `--sections "Intro:1-16,Verse:17-32"`.
   - Chords marked `?`. The likeliest alternative is listed.
3. **Transcribe the notes.** `tab-looper transcribe song.mp3 analysis.json`
   This adds the notes to the analysis. It works best on one or two guitars, and bars in sections with the same name are compared to steady the result ("Verse 1" and "Verse 2" count as the same). `--steps 4` listens for sixteenth notes in 4/4. With the Riley extra each bar is heard by itself, and `--method built-in` goes back to the usual way. Skip this step if you would rather write your own part.
4. **Start a song file.** `tab-looper new analysis.json --title "My Song" -o song.json`
5. **Edit the parts** in `song.json`. After a transcription each bar has its notes; otherwise it has a plain strum. Check the notes by ear, and the chord names and fingerings too. See [docs/song-format.md](docs/song-format.md). `tab-looper check song.json` points to the bar of any mistake.
6. **Build.** `tab-looper build song.json -o site`. Host the folder anywhere that serves files.

`--no-guitar` builds the page with diagrams only.

## What it can't do

- Transcription is a draft. Drums, singing and dense mixes add wrong notes. Strings played again while they still ring, as in fast strumming, are often missed without the Riley extra. Riley was trained on guitar alone, so singing may still mislead it. Bends, slides and lyrics aren't found.
- Alignment finds the rhythm of loosely timed playing less surely than where the notes fall. Check triplets and fast runs.
- Alignment needs a tab of the same arrangement, in standard tuning or with every string moved by the same amount. It can't skip a passage that the tab leaves out. Repeat signs and "x2" are ignored, since repeats are found from the recording. Lines that are nearly the same can be mistaken for each other.
- Chords are measured as major or minor only. Sevenths, suspensions and slash chords are yours to add.
- One meter per song. Tempo may drift by a few percent, but sudden tempo changes need `bar_times` written by hand.
- Dense or distorted mixes give more close calls.

## Use it from Python or JavaScript

```python
from tab_looper import audio, analysis, page
from tab_looper.song import Song

found = analysis.analyse(audio.load("song.mp3"), tuning=-2)
print(analysis.report(found))
page.build(Song.load("song.json"), "site")
```

In the browser, `web/diagram.js` draws one bar as SVG and `web/player.js` runs the page:
`mountLooper(element, data)` returns `{play, stop, to, state, destroy}`.

| File | Job |
|---|---|
| `tabtext.py` | Reading a plain text tab |
| `align.py` | Matching a tab to a recording, and comparing them |
| `analysis.py` | Tempo, beats, chords, sections |
| `transcribe.py` | The notes, and where to play them |
| `riley.py` | The optional neural network that finds notes |
| `notation.py` | Chord shapes and the picking notation |
| `song.py` | Song file, bar order, bar times |
| `synth.py` | The guitar sound |
| `page.py`, `web/` | The practice page |
| `demo.py` | The demo song and recording |

## Tests

    uv run --extra test pytest

The browser test needs Chrome or Chromium, and is skipped without it. Add `--extra riley` to test that part too. The tests never download the weights, so the ones that need them are skipped until you have used Riley once.

## Credits

The optional weights are by Xavier Riley and others, published under the MIT licence: [High Resolution Guitar Transcription via Domain Adaptation](https://arxiv.org/abs/2402.15258) and [GAPS](https://arxiv.org/abs/2408.08653). The network is from [Kong et al.](https://arxiv.org/abs/2010.01815)
