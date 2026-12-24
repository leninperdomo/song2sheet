"""Audio in, lead sheet out."""
import tempfile
from pathlib import Path

import numpy as np

from . import arrange, audio, harmony, melody, rhythm, score


def transcribe(path, start=0.0, seconds=30.0, tempo_scale=None, downbeat_shift=0, half_beat=False, style=None,
               title=None):
    stems = audio.separate(audio.load_clip(path, start, seconds))
    notes, source = melody.extract_melody(stems)
    beats, bpm = rhythm.track_beats(stems)
    if tempo_scale is None:
        tempo_scale = rhythm.readable_scale(notes, beats, bpm)
    beats, bpm = rhythm.rescale(beats, tempo_scale, half_beat), bpm * tempo_scale
    harm, bass = harmony.beat_features(stems, beats)
    per_beat, phase = harmony.find_chords(harm, bass, downbeat_shift,
                                           harmony.first_sounding_beat(stems, beats))

    # Put beat 0 of the score on a barline, leaving room for a pickup.
    pad = (-phase) % 4
    line = [(on + pad, dur, p) for on, dur, p in rhythm.quantize(notes, beats)]
    changes = [i for i in range(len(per_beat)) if i == 0 or per_beat[i] != per_beat[i - 1]]
    spans = [(float(i + pad), float(j - i), per_beat[i])
             for i, j in zip(changes, changes[1:] + [len(per_beat)])]

    # Drop empty bars at the start, and beats past the end of the clip.
    lead_in = 4 * int(min([n[0] for n in line], default=0) // 4)
    line = [(on - lead_in, dur, p) for on, dur, p in line]
    spans = [(max(on - lead_in, 0.0), on + dur - lead_in - max(on - lead_in, 0.0), c)
             for on, dur, c in spans if on + dur > lead_in]
    total = max([on + dur for on, dur, _ in line], default=4)
    bars = int(np.ceil(total / 4))
    spans = [(on, min(dur, bars * 4 - on), c) for on, dur, c in spans if on < bars * 4]
    if spans:  # let the last chord ring to the final barline
        spans[-1] = (spans[-1][0], bars * 4 - spans[-1][0], spans[-1][2])

    key_sig = harmony.find_key(harm, line)
    line, octave = arrange.fit_melody(line)
    style = style or arrange.pick_style(bpm)
    left = arrange.left_hand(spans, line, bars, bpm, style)
    names = harmony.spelling(*key_sig)
    sheet = score.build(title or Path(path).stem, line, left, spans, bpm, key_sig, names,
                        bars)
    with tempfile.TemporaryDirectory() as d:
        xml = Path(sheet.write("musicxml", fp=Path(d) / "s.musicxml")).read_text("utf-8")
        midi = Path(score.build_midi(line, left, bpm).write("midi", fp=Path(d) / "s.mid")).read_bytes()
    suffix = {"maj": "", "min": "m", "7": "7"}
    return {
        "musicxml": xml, "midi": midi, "bpm": round(bpm, 1), "bars": bars, "tempo_scale": tempo_scale,
        "key": f"{names[key_sig[0]].replace('-', 'b')} {key_sig[1]}", "melody_source": source,
        "melody": line, "left": left, "style": style, "melody_raised": octave > 0,
        "chords": [{"beat": on, "beats": dur,
                    "name": names[harmony.CHORDS[c][0]].replace("-", "b") + suffix[harmony.CHORDS[c][1]]}
                   for on, dur, c in spans],
        "raw_notes": notes, "beat_times": beats,
        "chord_times": [(float(beats[i]), float(beats[j]), harmony.CHORDS[per_beat[i]])
                        for i, j in zip(changes, changes[1:] + [len(per_beat)])],
    }
