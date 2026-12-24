"""Turn a melody and chords into something two hands can play."""
import numpy as np

from .harmony import CHORDS, QUALITIES

STYLES = ("held", "bass-chord", "broken")
MAX_SPAN = 12  # semitones one hand has to stretch, or leap between bass and chord
LOWEST = 33    # A1


def fit_melody(melody):
    """Move the whole tune up an octave if it sits where the left hand needs to be."""
    if melody and np.percentile([n[2] for n in melody], 10) < 57 and max(n[2] for n in melody) <= 72:
        return [(on, dur, p + 12) for on, dur, p in melody], 12
    return melody, 0


def pick_style(bpm):
    return "broken" if bpm < 84 else "bass-chord"


def _shapes(chord, ceiling):
    """Close-position voicings below the ceiling; thinner ones where there's little room."""
    root, quality = CHORDS[chord]
    tones = QUALITIES[quality]
    if len(tones) == 4:
        tones = (tones[0], tones[1], tones[3])  # the fifth is the note to leave out
    for wanted, floor in ((tones, 45), ((0, 7), 38), ((0,), 24)):  # full chords get muddy down low
        classes = [(root + t) % 12 for t in wanted]
        found = []
        for low in range(floor, min(ceiling, 60)):
            if low % 12 in classes:
                shape = tuple(sorted(low + (c - low) % 12 for c in classes))
                if shape[-1] < ceiling and shape[-1] <= 62:
                    found.append(shape)
        if found:
            return found
    return []


def _nearest(options, previous, home, hand=None):
    """Stay close to the last hand position, with a pull towards a comfortable register."""
    centre = np.mean
    if hand:  # where the hand was a moment ago: avoid leaping over an octave from there
        options = [s for s in options if abs(centre(s) - centre(hand)) <= MAX_SPAN] or options
    return min(options, key=lambda s: 0.4 * abs(centre(s) - home)
               + (abs(centre(s) - centre(previous)) if previous else 0))


def _pattern(style, start, length, shape, bass, fifth, bpm):
    """Lay one chord out over `length` beats: [(beat, duration, notes)]."""
    end = start + length
    if style == "held" or length < 2 or len(shape) < 2:
        return [(start, length, shape)]
    if style == "bass-chord":
        step = 2.0 if bpm > 140 else 1.0
        if length < 2 * step:
            step = 1.0
        out, at, hit = [], start, 0
        while at < end:
            dur = min(step, end - at)
            low = bass if hit % 4 == 0 or fifth is None else fifth
            out.append((at, dur, (low,) if hit % 2 == 0 else shape))
            at, hit = at + dur, hit + 1
        return out
    step = 1.0 if bpm > 120 else 0.5
    order = (0, 2, 1, 2) if len(shape) == 3 else (0, 1, 0, 1)
    count = int(np.ceil(length / step))
    return [(start + i * step, min(step, end - start - i * step), (shape[order[i % 4]],))
            for i in range(count)]


def left_hand(chords, melody, bars, bpm, style):
    """chords: [(beat, dur, chord index)]. Returns [(beat, dur, (midi, ...))]."""
    pieces = []
    for on, dur, c in chords:
        end = on + dur
        while on < end:  # one hand position per chord per bar
            stop = min(end, 4 * (on // 4 + 1))
            pieces.append((on, stop - on, c))
            on = stop
    out, last_shape, last_bass = [], None, None
    for on, dur, c in pieces:
        sounding = [p for s, d, p in melody if s < on + dur and s + d > on]
        ceiling = min(sounding, default=64)
        shapes = _shapes(c, ceiling)
        if not shapes:
            continue
        hand = out[-1][2] if out else None
        shape = _nearest(shapes, last_shape, 53, hand)
        root = CHORDS[c][0]
        reach = range(max(LOWEST, shape[0] - MAX_SPAN), shape[0])
        basses = [(b,) for b in reach if b % 12 == root]
        bass = _nearest(basses, last_bass, 42, hand)[0] if basses else shape[0]
        fifths = [b for b in reach if b % 12 == (root + 7) % 12]
        fifth = min(fifths, key=lambda b: abs(b - bass)) if fifths else None
        final = on >= 4 * (bars - 1)
        new = _pattern("held" if final else style, on, dur, shape, bass, fifth, bpm)
        if style == "broken" and out and len(out[-1][2]) == 1:
            # Finish the last pattern on a lower chord note if the hand must drop a long way.
            landing = np.mean(new[0][2])
            if abs(out[-1][2][0] - landing) > MAX_SPAN:
                closest = min(last_shape, key=lambda p: abs(p - landing))
                out[-1] = (*out[-1][:2], (closest,))
        out += new
        last_shape, last_bass = shape, (bass,)
    return out
