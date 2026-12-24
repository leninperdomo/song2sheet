"""Check the left hand obeys the rules of a real hand.  python -m tests.playable"""
import collections

import numpy as np

from song2sheet.arrange import LOWEST, MAX_SPAN, STYLES, left_hand
from song2sheet.harmony import CHORDS, QUALITIES


def problems(left, melody, chords, bars, bpm):
    found = collections.Counter()
    at = left[0][0] if left else 0  # a pickup may come before the first chord
    for i, (on, dur, notes) in enumerate(left):
        c = next(c for s, d, c in chords if s <= on < s + d)
        allowed = {(CHORDS[c][0] + t) % 12 for t in QUALITIES[CHORDS[c][1]]}
        found["wrong note for the chord"] += any(n % 12 not in allowed for n in notes)
        found["stretch too wide"] += max(notes) - min(notes) > MAX_SPAN
        found["off the low end"] += min(notes) < min(LOWEST, 24)
        found["hands collide"] += any(s < on + dur and s + d > on and p <= max(notes) for s, d, p in melody)
        found["overlap"] += on < at
        found["gap"] += on > at
        found["crosses barline"] += (on % 4) + dur > 4
        if i and on - left[i - 1][0] < 1 and 60 / bpm < 1:
            leap = abs(np.mean(notes) - np.mean(left[i - 1][2]))
            found["fast leap over an octave"] += leap > 12
        at = on + dur
    found["gap"] += at < bars * 4
    return found


def random_song(rng):
    bars = int(rng.integers(2, 12))
    chords, at = [], 0
    while at < bars * 4:
        d = min(int(rng.choice([1, 2, 3, 4, 4, 8])), bars * 4 - at)
        chords.append((float(at), float(d), int(rng.integers(len(CHORDS)))))
        at += d
    melody, at, p = [], 0.0, int(rng.integers(57, 75))
    while at < bars * 4:
        d = float(min(rng.choice([.25, .5, 1, 2]), bars * 4 - at))
        p = int(np.clip(p + rng.integers(-5, 6), 50, 84))
        if rng.random() > .15:
            melody.append((at, d, p))
        at += d
    return chords, melody, bars, float(rng.uniform(60, 190))


if __name__ == "__main__":
    rng, total, hits = np.random.default_rng(1), collections.Counter(), 0
    for _ in range(3000):
        chords, melody, bars, bpm = random_song(rng)
        for style in STYLES:
            left = left_hand(chords, melody, bars, bpm, style)
            total += problems(left, melody, chords, bars, bpm)
            hits += len(left)
    print(f"9000 arrangements, {hits} left-hand events:", {k: v for k, v in total.items() if v} or "no problems")
