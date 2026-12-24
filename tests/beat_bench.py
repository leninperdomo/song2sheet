"""Beat tracking on synthetic drum patterns with tempo drift.  python -m tests.beat_bench"""
import numpy as np

from song2sheet import rhythm

RATE = 22050 / 256


def pattern(bpm, drift, seed):
    """Onset envelope of kick/snare/hats with syncopated extras; returns (env, true beats)."""
    rng = np.random.default_rng(seed)
    n = int(30 * RATE)
    beats, t = [], rng.uniform(.1, .6)
    while t < 29.8:
        beats.append(t)
        t += 60 / (bpm * (1 + drift * np.sin(2 * np.pi * t / 30)))
    beats = np.array(beats)
    env = rng.gamma(1, .08, n)
    for a, b in zip(beats[:-1], beats[1:]):
        for frac, level, chance in ((0, 1, .95), (.5, .5, .8), (.75, .5, .25), (.25, .4, .15)):
            if rng.random() < chance:
                i = (a + frac * (b - a) + rng.normal(0, .008)) * RATE
                env += level * np.exp(-.5 * (np.arange(n) - i) ** 2)
    return env, beats


if __name__ == "__main__":
    for drift in (0, .01, .03):
        hits, same = [], []
        for seed in range(24):
            bpm = np.random.default_rng(seed + 99).uniform(72, 145)
            env, truth = pattern(bpm, drift, seed)
            est = rhythm._best_beats(env, RATE) / RATE
            step = 60 / bpm
            hits.append(np.mean([np.abs(est - b).min() < .12 * step for b in truth]))
            same.append(abs(np.median(np.diff(est)) / step - 1) < .05)
        print(f"drift {drift:.0%}: beats found {np.mean(hits):.0%}, right tempo {np.mean(same):.0%}")
