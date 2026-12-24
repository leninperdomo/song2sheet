"""Rhythm notation under loose, human timing.  python -m tests.rhythm_bench

No audio: known tunes are perturbed the way a singer (and a transcriber) would, then notated.
"""
import numpy as np

from song2sheet import rhythm
from tests.songs import SONGS, _tune

SYNC_A = _tune("G4:.5 A4:.5 C5:1 A4:.5 G4:1 E4:.5 G4:1.5 E4:.5 D4:2 E4:.25 E4:.25 G4:.5 A4:1 G4:.5 E4:.5 "
               "D4:1 C4:3 R:1")
SYNC_B = _tune("E4:.5 G4:.5 G4:.25 A4:.25 G4:.5 E4:1 R:1 C5:1.5 B4:.5 A4:.5 G4:1.5 A4:.75 G4:.25 E4:1 "
               "D4:.5 E4:.5 G4:1 C4:3 R:1")
TUNES = {  # name: (tune, bpm, pickup)
    "ode": (SONGS["ode"][0], 112, 0), "saints": (SONGS["saints"][0], 126, 3), "sync_a": (SYNC_A, 92, 0),
    "twinkle": (SONGS["twinkle"][0], 92, 0), "auralee": (SONGS["auralee"][0], 104, 0),
    "sync_b": (SYNC_B, 88, 0),
}
TUNED_ON, HELD_OUT = ("ode", "saints", "sync_a"), ("twinkle", "auralee", "sync_b")


def perform(name, seed):
    """Return (notes in seconds, beat times, truth in beats)."""
    tune, bpm, pickup = TUNES[name]
    rng, spb = np.random.default_rng(seed), 60 / bpm
    lag, wander = rng.uniform(-.02, .07), rng.uniform(0, 6.3)
    notes, truth, beat = [], [], float((4 - pickup) % 4)
    for m, d in tune:
        if m is not None:
            truth.append((beat, d, m))
            s = beat * spb + lag + .025 * np.sin(beat / 5 + wander) + rng.normal(0, .03)
            e = max(s + .09, (beat + d) * spb - rng.uniform(0, .25) * d * spb)
            if notes and notes[-1][1] > s:
                notes[-1] = (notes[-1][0], s, *notes[-1][2:])
            if rng.random() < .15 and d >= .5:  # slide up into the note
                cut = s + rng.uniform(.05, .1)
                notes.append((s, cut, m - int(rng.integers(1, 3)), .5))
                s = cut
            notes.append((s, e, m, .7))
        beat += d
    beats = np.arange(int(beat) + 5) * spb
    return [n for n in notes if n[1] - n[0] > .03], beats, truth


def score(fn, names, seeds=range(30)):
    place, full, extra = [], [], []
    for name in names:
        for seed in seeds:
            notes, beats, truth = perform(name, seed)
            out = fn(notes, beats)
            for keep, bag in ((lambda n: (n[0], n[2]), place), (lambda n: tuple(n), full)):
                a, b = {keep(n) for n in out}, {keep(n) for n in truth}
                bag.append(2 * len(a & b) / (len(a) + len(b)))
            extra.append(rhythm.fussiness(out) - rhythm.fussiness(truth))
    return np.mean(place), np.mean(full), np.mean(extra)


if __name__ == "__main__":
    for label, names in (("tuned on", TUNED_ON), ("held out", HELD_OUT)):
        for name in names:
            p, f, x = score(rhythm.quantize, [name])
            print(f"{label} {name:8} position {p:4.0%}  +length {f:4.0%}  extra sixteenth-notes {x:+.0%}", end="")
            bpm = TUNES[name][1]
            wrong = np.mean([rhythm.readable_scale(*perform(name, i)[:2], bpm) != 1 for i in range(30)])
            print(f"  tempo wrongly doubled {wrong:.0%}")
