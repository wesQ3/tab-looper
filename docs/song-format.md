# Song file

A JSON file. `tab-looper align` or `tab-looper new` writes the first version, and `examples/paper-lanterns.json` is a complete one.

| Key | Meaning |
|---|---|
| `title`, `artist` | Shown on the page |
| `bpm`, `bar1` | Steady tempo: beats a minute, and the time in seconds of bar 1, beat 1 |
| `bar_times` | Drifting tempo, in place of the two above: the start of every bar in seconds, plus the end of the last |
| `meter`, `steps_per_beat` | Beats a bar (4) and steps a beat (2). 4/4 in eighth notes has 8 steps |
| `tuning` | Semitones from standard. `-2` is D standard, `3` is capo 3 |
| `duration` | Length of the measured recording, so the page can warn about a different version |
| `parts` | Each part is a list of bars |
| `form` | The parts in playing order |
| `shapes` | Your own chord shapes |
| `fingers` | Left-hand fingers for notes outside a shape |
| `notes` | Lines of text for the foot of the page |
| `theme` | Colours, by the names in `page.py` |

## Bars

```json
{"chord": "Am", "plain": "50 42 32 21 42+10 32 21 32", "play": "50 42 32 20*/h21* 42+10 32 23* 21"}
```

`play` is the full version. `plain` is an optional simpler one. With neither, or with just `"Am"`, the bar gets a plain strum.
A bar with two chords is `"Am|C"`: they split it evenly.

Write one step per slot, separated by spaces.

| Write | Meaning |
|---|---|
| `50` | String 5, open. The string comes first, then the fret |
| `5(12)` | String 5, fret 12 |
| `42+10` | Two strings together |
| `h21` `p20` | Hammer-on, pull-off |
| `s44` | Slide into string 4, fret 4, without picking it again |
| `m63` | Palm-muted |
| `21*` | Optional flourish, shown in the accent colour |
| `20/21` | Two notes in one step |
| `D` `U` | Full strum down; strong strum up on the top four strings |
| `d` `u` | Light strum down on the top four strings; light strum up on the top three |
| `r` | Low, palm-muted downstroke |
| `D@23*` | Strum with string 2 changed to fret 3 |
| `X` | Percussive tap that stops the strings |
| `-` | Let it ring |

## Form

```json
{"part": "chorus", "title": "Chorus 1", "bars": [1, 4], "plain": true, "level": 1.1}
```

Only `part` is needed. `bars` plays some of the part, counting from 1. `plain` uses the simpler version. `level` is loudness, where 1 is normal.
Bars must follow the recording one for one, because the page uses their order to find its place in the song.

## Shapes

```json
"shapes": {"D/F#": {"frets": "200232", "fingers": "200132"}}
```

Both run from string 6 to string 1. Use `x` for a string that isn't played, and a list such as `[-1, 10, 12, 12, 11, 10]` for frets above 9.
Common open chords are built in. Other major and minor chords get a barre shape.

`"fingers": {"Am": {"5:2": 2}}` means that over Am, string 5 fret 2 is played with finger 2.
