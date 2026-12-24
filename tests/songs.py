"""Public-domain tunes rendered as a small band, so the right answer is known exactly."""
import numpy as np
from scipy.signal import butter, lfilter

SR = 44100
PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def _midi(n):
    return 12 * (int(n[-1]) + 1) + PC[n[0]] + n.count("#") - n.count("b")


def _tune(text):
    return [(None if n == "R" else _midi(n), float(d)) for n, d in (t.split(":") for t in text.split())]


# tune, chords (root, quality, beats), transpose, bpm, pickup beats
SONGS = {
    "ode": (_tune("E4:1 E4:1 F4:1 G4:1 G4:1 F4:1 E4:1 D4:1 C4:1 C4:1 D4:1 E4:1 E4:1.5 D4:.5 D4:2 "
                  "E4:1 E4:1 F4:1 G4:1 G4:1 F4:1 E4:1 D4:1 C4:1 C4:1 D4:1 E4:1 D4:1.5 C4:.5 C4:2"),
            [("C", "maj", 4), ("G", "maj", 4), ("A", "min", 4), ("G", "maj", 4),
             ("C", "maj", 4), ("G", "maj", 4), ("F", "maj", 4), ("C", "maj", 4)], 2, 112, 0),
    "twinkle": (_tune("C4:1 C4:1 G4:1 G4:1 A4:1 A4:1 G4:2 F4:1 F4:1 E4:1 E4:1 D4:1 D4:1 C4:2 "
                      "G4:1 G4:1 F4:1 F4:1 E4:1 E4:1 D4:2 G4:1 G4:1 F4:1 F4:1 E4:1 E4:1 D4:2"),
                [("C", "maj", 4), ("F", "maj", 2), ("C", "maj", 2), ("F", "maj", 2), ("C", "maj", 2),
                 ("G", "maj", 2), ("C", "maj", 2), ("C", "maj", 2), ("F", "maj", 2), ("C", "maj", 2),
                 ("G", "maj", 2), ("C", "maj", 2), ("F", "maj", 2), ("C", "maj", 2), ("G", "maj", 2)],
                7, 92, 0),
    "saints": (_tune("C4:1 E4:1 F4:1 G4:4 R:1 C4:1 E4:1 F4:1 G4:4 R:1 C4:1 E4:1 F4:1 G4:2 E4:2 C4:2 "
                     "E4:2 D4:4 R:1 E4:1 E4:1 D4:1 C4:3 C4:1 E4:2 G4:1 G4:1 F4:4"),
               [("C", "maj", 4), ("C", "maj", 4), ("C", "maj", 4), ("C", "maj", 4), ("C", "maj", 4),
                ("A", "min", 4), ("G", "maj", 4), ("G", "maj", 4), ("C", "maj", 4), ("C", "maj", 4),
                ("F", "maj", 4)], 5, 126, 3),
    # Held out: added after the pipeline was tuned on the three above.
    "auralee": (_tune("G4:1 C5:1 B4:1 C5:1 D5:1 A4:1 D5:2 C5:1 B4:1 A4:1 B4:1 C5:4 "
                      "G4:1 C5:1 B4:1 C5:1 D5:1 A4:1 D5:2 C5:1 B4:1 A4:1 B4:1 C5:4"),
                [("C", "maj", 4), ("D", "min", 4), ("G", "maj", 4), ("C", "maj", 4)] * 2, -2, 104, 0),
}


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def _env(n, a=0.02, r=0.05):
    e = np.ones(n)
    a, r = int(a * SR), min(int(r * SR), n // 2)
    e[:a] = np.linspace(0, 1, a)
    e[-r:] = np.linspace(1, 0, r)
    return e


def _sing(m, dur):
    t = np.arange(int(dur * SR)) / SR
    vib = 0.25 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.2) * 4, 0, 1)
    phase = 2 * np.pi * np.cumsum(_hz(m + vib - 0.6 * np.exp(-t * 40))) / SR
    src = sum(np.sin(k * phase) / k for k in range(1, 25))
    out = np.zeros_like(t)
    for f, bw, g in ((700, 110, 1), (1220, 120, .6), (2600, 160, .3)):  # "ah"
        b, a = butter(1, [(f - bw) / (SR / 2), (f + bw) / (SR / 2)], "band")
        out += g * lfilter(b, a, src)
    return (out + 0.15 * src) * _env(len(t))


def _pluck(m, dur, decay):
    t = np.arange(int(dur * SR)) / SR
    return sum(np.sin(2 * np.pi * _hz(m) * k * t) / k ** 1.5 for k in range(1, 8)) * np.exp(-t * decay) * _env(len(t), .004)


def render(name):
    """Return (audio, truth). Truth has notes/chords in seconds and notes in beats."""
    tune, chords, shift, bpm, pickup = SONGS[name]
    spb, rng = 60 / bpm, np.random.default_rng(0)
    lead = 0.4
    total = pickup + sum(c[2] for c in chords)
    y = np.zeros(int((lead + total * spb + 1) * SR))

    def add(sig, beat, gain):
        i = int((lead + beat * spb) * SR)
        y[i:i + len(sig)] += gain * sig[:len(y) - i]

    notes, beat = [], 0.0
    for m, d in tune:
        if m is not None:
            add(_sing(m + shift, d * spb * .93), beat, .22)
            notes.append((beat, d, m + shift))
        beat += d
    spans, beat = [], float(pickup)
    for root, q, d in chords:
        r = (PC[root] + shift) % 12
        for b in range(d):
            for i in (0, 3 if q == "min" else 4, 7):
                add(_pluck(48 + r + i, spb, 2.5), beat + b, .05)
            add(_pluck(36 + r, spb * .9, 2), beat + b, .16)
        spans.append((lead + beat * spb, lead + (beat + d) * spb, (r, q)))
        beat += d
    t = np.arange(int(.2 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 * t + 6 * (1 - np.exp(-t * 30)))) * np.exp(-t * 18)
    snare = (rng.normal(size=len(t)) * .5 + np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 25)
    hat = np.diff(rng.normal(size=len(t) + 1)) * np.exp(-t * 80)
    for b in range(total):
        add(kick if (b - pickup) % 2 == 0 else snare, b, .3)
        add(hat, b, .06)
        add(hat, b + .5, .06)
    truth = dict(notes=[(lead + b * spb, lead + (b + d) * spb, m) for b, d, m in notes],
                 chords=spans, beats=[((b - pickup) % 4 + 4 * ((b - pickup) // 4), d, m) for b, d, m in notes],
                 bpm=bpm, key=shift % 12)
    return y / np.abs(y).max() * .8, truth
