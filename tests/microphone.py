"""Accuracy when a song is heard through a microphone.  python -m tests.microphone [song ...]

Simulated: small-speaker frequency range, room echo and background noise.
"""
import sys

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from tests import evaluate
from tests.songs import SONGS, SR, render


def through_microphone(y, seed=0, echo=0.35, noise_db=-30):
    rng = np.random.default_rng(seed)
    t = np.arange(int(echo * SR)) / SR
    room = rng.normal(size=len(t)) * np.exp(-6.9 * t / echo) * 0.03
    room[0] = 1
    heard = fftconvolve(y, room)[:len(y)]
    heard = sosfilt(butter(2, (130, 9000), "band", fs=SR, output="sos"), heard)
    noise = np.cumsum(rng.normal(size=len(y)))
    noise = sosfilt(butter(2, 60, "high", fs=SR, output="sos"), noise)
    heard += noise / noise.std() * heard.std() * 10 ** (noise_db / 20)
    return heard / np.abs(heard).max() * 0.9


if __name__ == "__main__":
    def rendered(name):
        y, truth = render(name)
        return through_microphone(y), truth
    evaluate.render = rendered
    for song in sys.argv[1:] or SONGS:
        evaluate.evaluate(song)
