"""Score the pipeline on songs with known answers.  python -m tests.evaluate [song ...]"""
import sys
import tempfile
import time
from pathlib import Path

import mir_eval
import numpy as np
import soundfile as sf

from song2sheet.pipeline import transcribe
from tests.songs import SONGS, SR, render


def f1(hit, a, b):
    return 2 * hit / max(a + b, 1)


def written_f1(est, ref, with_length):
    """Exact match on the page, allowing whole-bar shifts only."""
    def sets(shift):
        return {(n[0] + shift, n[2]) + ((n[1],) if with_length else ()) for n in est}
    want = {(n[0], n[2]) + ((n[1],) if with_length else ()) for n in ref}
    return max(f1(len(sets(4 * k) & want), len(est), len(ref)) for k in range(-3, 4))


def evaluate(name):
    y, truth = render(name)
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / f"{name}.wav"
        sf.write(wav, y, SR)
        t = time.time()
        r = transcribe(wav)
        took = time.time() - t
    iv = np.array([n[:2] for n in truth["notes"]])
    hz = mir_eval.util.midi_to_hz(np.array([n[2] for n in truth["notes"]]))
    eiv = np.array([n[:2] for n in r["raw_notes"]])
    ehz = mir_eval.util.midi_to_hz(np.array([n[2] for n in r["raw_notes"]]))
    heard = mir_eval.transcription.precision_recall_f1_overlap(
        iv, hz, eiv, ehz, onset_tolerance=.1, offset_ratio=None)[2]
    grid = np.arange(truth["chords"][0][0], truth["chords"][-1][1], .05)

    def at(spans, x):
        return next(((c[0], c[1].replace("7", "maj")) for a, b, c in spans if a <= x < b), None)
    chords = np.mean([at(truth["chords"], x) == at(r["chord_times"], x) for x in grid])
    print(f"{name:8} heard {heard:4.0%} | written pitch+position {written_f1(r['melody'], truth['beats'], False):4.0%}"
          f" +length {written_f1(r['melody'], truth['beats'], True):4.0%} | chords {chords:4.0%}"
          f" | bpm {r['bpm']} (true {truth['bpm']}) | {r['key']} (true pc {truth['key']})"
          f" | from {r['melody_source']} | {took:.0f}s")
    return r, truth


if __name__ == "__main__":
    for song in sys.argv[1:] or SONGS:
        evaluate(song)
