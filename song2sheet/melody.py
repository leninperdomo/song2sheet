"""Transcribe the lead line to a single-voice list of (start, end, midi, loudness)."""
import contextlib
import io
import logging
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SR, rms

_model = None


def _transcribe(y, low, high):
    global _model
    logging.getLogger().setLevel(logging.ERROR)  # basic-pitch warns about unused backends
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict

    if _model is None:
        _model = Model(Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx")
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "stem.wav"
        sf.write(wav, y, SR)
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, events = predict(wav, _model, minimum_note_length=100,
                                   minimum_frequency=low, maximum_frequency=high)
    return sorted((float(s), float(e), int(p), float(a)) for s, e, p, a, _ in events)


def single_voice(notes, prefer_high=False):
    """Reduce overlapping notes to one line, keeping the strongest."""
    def strength(n):
        return n[3] + (0.02 * (n[2] - 60) if prefer_high else 0)

    kept = []
    for n in sorted(notes, key=strength, reverse=True):
        start, end = n[0], n[1]
        clash = False
        for k in kept:
            overlap = min(end, k[1]) - max(start, k[0])
            if overlap > 0.5 * min(end - start, k[1] - k[0]):
                clash = True
                break
        if not clash:
            kept.append(n)
    kept.sort()
    line = []
    for i, (s, e, p, a) in enumerate(kept):
        if i + 1 < len(kept):
            e = min(e, kept[i + 1][0])
        if e - s >= 0.06:
            line.append((s, e, p, a))
    return line


def _pitch_envelope(y, midi, start, end):
    """Loudness of one pitch (fundamental + octave) over time, in 5 ms steps."""
    a, b = max(0, int(start * SR)), min(len(y), int(end * SR))
    t = np.arange(b - a) / SR
    hop, total = SR // 200, 0
    kernel = np.hanning(9) / np.hanning(9).sum()  # about 25 ms
    for h in (1, 2):
        f = 440 * 2 ** ((midi - 69) / 12) * h
        z = y[a:b] * np.exp(-2j * np.pi * f * t)
        blocks = z[:len(z) // hop * hop].reshape(-1, hop).mean(1)
        total = total + np.abs(np.convolve(blocks, kernel, mode="same"))
    return total


def merge_splits(line, y):
    """Rejoin held notes that were cut in two, unless the sound really dips between them."""
    out = []
    for n in line:
        if out and out[-1][2] == n[2] and n[0] - out[-1][1] < 0.08:
            p = out[-1]
            env = _pitch_envelope(y, n[2], n[0] - 0.2, n[0] + 0.2)
            mid = len(env) // 2
            dip = env[max(0, mid - 14):mid + 8].min()
            around = min(np.median(env[4:mid]), np.median(env[mid:-4])) if len(env) > 20 else 0
            if dip > 0.5 * around:  # less than a 6 dB dip: same note
                out[-1] = (p[0], n[1], p[2], max(p[3], n[3]))
                continue
        out.append(n)
    return out


def extract_melody(stems):
    """Use the vocal if there is one, otherwise the top line of the instruments."""
    if rms(stems["vocals"]) > 0.15 * rms(stems["mix"]):
        line = merge_splits(single_voice(_transcribe(stems["vocals"], 80, 1200)), stems["vocals"])
        if len(line) >= 4:
            return line, "vocals"
    lead = stems["other"] + stems["vocals"]
    line = single_voice(_transcribe(lead, 200, 2100), prefer_high=True)
    return merge_splits(line, lead), "instruments"
