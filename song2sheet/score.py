"""Write the lead sheet as MusicXML and MIDI."""
from music21 import (chord, clef, harmony, instrument, key, layout, metadata, meter, note, pitch,
                     stream, tempo)

from .harmony import CHORDS


def _named(midi, names):
    p = pitch.Pitch(names[midi % 12])
    p.octave = midi // 12 - 1
    return p


def _hand(events, bars, names, key_sig, sign, mark=None):
    """One staff. events: [(beat, dur, (midi, ...))] in order, without overlaps."""
    part = stream.PartStaff()
    part.append(sign)
    part.append(key.Key(names[key_sig[0]], key_sig[1]))
    part.append(meter.TimeSignature("4/4"))
    if mark:
        part.append(tempo.MetronomeMark(number=round(mark)))
    at = 0.0
    for on, dur, pitches in events:
        if on > at:
            part.insert(at, note.Rest(quarterLength=on - at))
        named = [_named(m, names) for m in pitches]
        n = note.Note(named[0]) if len(named) == 1 else chord.Chord(named)
        n.quarterLength = dur
        part.insert(on, n)
        at = on + dur
    if at < bars * 4:
        part.insert(at, note.Rest(quarterLength=bars * 4 - at))
    return part.makeNotation()


def build(title, melody, left, chords, bpm, key_sig, names, bars):
    """A piano score with chord symbols. chords: [(beat, dur, chord index)]."""
    right = _hand([(on, dur, (m,)) for on, dur, m in melody], bars, names, key_sig,
                  clef.TrebleClef(), bpm)
    lower = _hand(left, bars, names, key_sig, clef.BassClef())
    for on, _, c in chords:
        root, quality = CHORDS[c]
        kind = {"maj": "major", "min": "minor", "7": "dominant-seventh"}[quality]
        right.measure(int(on // 4) + 1).insert(on % 4, harmony.ChordSymbol(root=names[root], kind=kind))
    sheet = stream.Score()
    sheet.metadata = metadata.Metadata(title=title, composer="Draft by song2sheet")
    sheet.insert(0, right)
    sheet.insert(0, lower)
    sheet.insert(0, layout.StaffGroup([right, lower], symbol="brace", barTogether=True))
    return sheet


def build_midi(melody, left, bpm):
    right, lower = stream.Part(), stream.Part()
    for p in (right, lower):
        p.insert(0, instrument.Piano())
    right.insert(0, tempo.MetronomeMark(number=round(bpm)))
    for on, dur, midi in melody:
        right.insert(on, note.Note(midi, quarterLength=dur))
    for on, dur, pitches in left:
        lower.insert(on, chord.Chord(list(pitches), quarterLength=dur))
    return stream.Score([right, lower])
