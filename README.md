# song2sheet

Turns up to a minute of a song into a draft piano score: melody in the right hand, an accompaniment
built from the chords in the left, plus chord symbols. Upload a file or record a song as it plays, then
listen back while the on-screen piano shows both hands.

**[Try the online demo](https://leninperdomo.github.io/song2sheet/)** with four ready-made scores.

![A two-hand score of Ode to Joy, with the keys lighting up during playback](docs/score.jpg)

The full app runs on your own computer. No audio is uploaded anywhere.

## How it works


1. **Separate** the clip into vocals, bass, drums and other (Demucs)
2. **Transcribe** the lead line (Basic Pitch), reduce it to one voice, rejoin split notes
3. **Track beats**, preferring one steady tempo when it explains the drums nearly as well, then choose
   the rhythm of all the notes together, allowing for a singer's loose timing. Melodies made mostly of
   sixteenths are written at double tempo as eighths
4. **Find chords** with a Viterbi search that prefers changes on downbeats, which also places the barlines
5. **Arrange** the left hand as held chords, bass and chords, or broken chords. It moves as little as
   possible between chords, stays within an octave stretch and keeps clear of the melody
6. **Write** MusicXML and MIDI (music21), shown in the browser with OpenSheetMusicDisplay

## Set up (Windows, Python 3.14)

Use a short path for the environment: some packages exceed Windows' path limit in deep folders.

    git clone https://github.com/leninperdomo/song2sheet
    cd song2sheet
    python -m venv C:\venvs\song2sheet
    C:\venvs\song2sheet\Scripts\activate
    pip install -r requirements.txt
    pip install --no-deps basic-pitch

`--no-deps` skips Basic Pitch's TensorFlow requirement; its bundled ONNX model is used instead.
Demucs downloads its model on first use.

## Use

    python -m song2sheet.server          # then open http://localhost:8765
    python -m song2sheet song.mp3 --start 40 --seconds 30

On the page, either **upload a file** or **record it playing**, for up to 60 seconds. Recording can listen to:

- **Microphone:** a song playing in the room. Keep other noise low.
- **This computer's sound:** a browser tab or, on Windows, everything the computer plays. This is clearer
  than the microphone. It needs Chrome or Edge.

Recordings stay on this computer.

## Online demo

The demo has no server. `python -m demo.build` runs the pipeline on the four test songs and saves the page and
scores to `site/`, which is published from the `gh-pages` branch.

## Accuracy

`python -m tests.evaluate` renders public-domain tunes with a synthetic band and compares the result
with the known notes. "Written" means the right pitch at the right place in the bar, and right length.

| Song | Written melody | Chords (by time) |
|---|---|---|
| Ode to Joy | 100% | 100% |
| Twinkle Twinkle | 100% | 93% |
| When the Saints | 94% | 100% |
| Aura Lee (held out from tuning) | 100% | 100% |

These are clean, simple, synthetic recordings. Expect noticeably worse results on real songs.

`python -m tests.microphone` repeats this with simulated microphone sound (small speaker, room echo, noise).
Written melody drops to 69% on Ode to Joy, whose repeated notes blur together, and stays at 93-100% on
the others. Chords stay at 81-99%.

Three faster checks need no audio: `python -m tests.playable` (left-hand stretches, leaps and
collisions over 9,000 random arrangements), `python -m tests.rhythm_bench` (notating loose, human timing) and
`python -m tests.beat_bench` (tempo drift and busy off-beats).

## Limits

- The left hand is a simple pattern based on the chords, not a transcription of the recording
- 4/4 only, no triplets, and only major, minor and dominant-seventh chords
- Tempo can come out at half or double speed, and barlines can be shifted; the page has buttons for both, and for
  notes that land half a beat off
- Separated stems are cached in the system temp folder under `song2sheet-cache`

## Credits

Built on [Demucs](https://pypi.org/project/demucs/), [Basic Pitch](https://github.com/spotify/basic-pitch),
[librosa](https://librosa.org), [music21](https://github.com/cuthbertLab/music21) and
[OpenSheetMusicDisplay](https://opensheetmusicdisplay.org), which is included in `web/` under the licences
in `licenses/`. Built with help from Claude Code.

## Licence

[MIT](LICENSE). The bundled OpenSheetMusicDisplay keeps its own licence, in `licenses/`.
