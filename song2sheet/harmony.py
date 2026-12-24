"""Chords, key and barline position."""
import librosa
import numpy as np

from .audio import SR

SHARP = "C C# D D# E F F# G G# A A# B".split()
FLAT = "C D- D E- E F G- G A- A B- B".split()  # music21 writes flats as '-'
QUALITIES = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10)}
CHORDS = [(root, q) for q in QUALITIES for root in range(12)]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _chroma(y, fmin, octaves, beats):
    y = librosa.resample(y, orig_sr=SR, target_sr=22050)
    c = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=512, fmin=librosa.note_to_hz(fmin),
                                   n_octaves=octaves, norm=None)
    t = librosa.times_like(c, sr=22050, hop_length=512)
    rows = []
    for a, b in zip(beats[:-1], beats[1:]):
        m = (t >= a) & (t < b)
        rows.append(c[:, m].mean(1) if m.any() else np.zeros(12))
    x = np.array(rows)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def beat_features(stems, beats):
    return (_chroma(stems["other"] + 0.5 * stems["bass"], "C2", 5, beats),
            _chroma(stems["bass"], "C1", 3, beats))


def _scores(harm, bass):
    s = np.zeros((len(harm), len(CHORDS)))
    for j, (root, q) in enumerate(CHORDS):
        t = np.zeros(12)
        t[[(root + i) % 12 for i in QUALITIES[q]]] = 1
        s[:, j] = harm @ (t / np.linalg.norm(t)) + 0.35 * bass[:, root]
        if q == "7":
            s[:, j] -= 0.05  # needs real evidence for the seventh
    return s


def _viterbi(scores, change_cost):
    """change_cost[i] is the price of a new chord arriving on beat i."""
    n, k = scores.shape
    best, back = scores[0].copy(), np.zeros((n, k), int)
    for i in range(1, n):
        jump = best.max() - change_cost[i]
        back[i] = np.where(best >= jump, np.arange(k), best.argmax())
        best = np.maximum(best, jump) + scores[i]
    path = [int(best.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


def first_sounding_beat(stems, beats):
    """Index of the beat where the music starts."""
    y = np.abs(stems["mix"])
    level = np.array([y[max(0, int(a * SR)):max(1, int(b * SR))].mean()
                      for a, b in zip(beats[:-1], beats[1:])])
    return int(np.argmax(level > 0.25 * np.median(level)))


def find_chords(harm, bass, downbeat_shift=0, first=0):
    """Return ([chord index per beat], phase), where phase is the first downbeat's index."""
    s = _scores(harm, bass)
    n = len(s)
    idx = np.arange(n)
    # Chords usually change on downbeats: pick the phase that explains the audio best.
    # When two readings nearly tie, assume the music starts on a downbeat.
    options = []
    for phase in range(4):
        pos = (idx - phase) % 4
        cost = np.choose(pos, [0.25, 2.0, 0.6, 2.0])
        path = _viterbi(s, cost)
        total = s[idx, path].sum() - sum(cost[i] for i in range(1, n) if path[i] != path[i - 1])
        options.append((total + (0.5 if phase == first % 4 else 0), phase))
    phase = (max(options)[1] + downbeat_shift) % 4
    pos = (idx - phase) % 4
    return _viterbi(s, np.choose(pos, [0.25, 2.0, 0.6, 2.0])), phase


def find_key(harm, melody):
    """Return (tonic pitch class, 'major' | 'minor')."""
    hist = harm.sum(0) / (harm.sum() + 1e-6)
    mel = np.zeros(12)
    for _, dur, p in melody:
        mel[p % 12] += dur
    hist = hist + mel / (mel.sum() + 1e-6)
    return max(((np.corrcoef(np.roll(prof, k), hist)[0, 1], k, mode)
                for mode, prof in (("major", MAJOR), ("minor", MINOR)) for k in range(12)))[1:]


def spelling(tonic, mode):
    """Note names that suit the key signature."""
    relative_major = tonic if mode == "major" else (tonic + 3) % 12
    return FLAT if relative_major in (5, 10, 3, 8, 1) else SHARP
