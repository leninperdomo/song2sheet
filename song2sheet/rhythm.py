"""Beat tracking and snapping times to a notated grid."""
import librosa
import numpy as np

from .audio import SR, rms

SMALLEST = 0.25  # a sixteenth note, in beats


def _pick_beats(env, period, tightness=600.0):
    """Ellis (2007) dynamic-programming beat tracker; returns frame indices.

    Written out here because librosa's compiled version crashes on Python 3.14
    when numba reloads it from its cache.
    """
    env = env / (env.std() + 1e-9)
    width = int(round(period))
    window = np.exp(-0.5 * (np.arange(-width, width + 1) * 32.0 / period) ** 2)
    local = np.convolve(env, window, mode="same")
    lags = np.arange(int(round(period / 2)), int(round(2 * period)) + 1)
    penalty = -tightness * np.log(lags / period) ** 2
    total, back = local.copy(), np.full(len(local), -1)
    for i in range(lags[0], len(local)):
        usable = lags[lags <= i]
        options = total[i - usable] + penalty[:len(usable)]
        j = int(options.argmax())
        if options[j] > 0:
            total[i] += options[j]
            back[i] = i - usable[j]
    tail = max(0, len(total) - width)
    beats = [tail + int(total[tail:].argmax())]
    while back[beats[-1]] >= 0:
        beats.append(int(back[beats[-1]]))
    return np.array(beats[::-1])


def _tempo_candidates(env, rate, count=4):
    """Steady tempos (BPM) that line up with the onsets, best first.

    Correlating with sinusoids over the whole clip resolves tempo far more finely than
    autocorrelation, whose whole-frame lags put a slow drift into the beat grid.
    """
    bpms = np.arange(50, 201, 0.1)
    t = np.arange(len(env)) / rate
    x = (env - env.mean()) * np.hanning(len(env))

    def power(f):
        return np.abs(np.exp(-2j * np.pi * f[:, None] * t[None, ::4]) @ _thin(x))

    strength = power(bpms / 60) + 0.5 * power(bpms / 30)
    strength *= np.exp(-0.5 * (np.log2(bpms / 105) / 0.7) ** 2)
    found = []
    for i in np.argsort(-strength):
        if all(abs(bpms[i] / b - 1) > 0.04 for b in found):
            found.append(float(bpms[i]))
        if len(found) == count:
            return found
    return found


def _thin(x):
    """Every fourth frame, after averaging (keeps the tempo range, costs a quarter)."""
    return np.convolve(x, np.ones(4) / 4, mode="same")[::4]


def _steady_grid(peak, rate, bpm):
    """Best constant-tempo grid near bpm. Returns (mean onset level, beat frames)."""
    best = (-np.inf, None)
    for b in np.arange(bpm * 0.98, bpm * 1.02, 0.05):
        period = 60 * rate / b
        for start in np.arange(0, period, 1.0):
            grid = np.arange(start, len(peak) - 1, period)
            fit = peak[np.round(grid).astype(int)].mean()
            if fit > best[0]:
                best = (fit, grid)
    return best


def _best_beats(env, rate):
    """Track beats at each plausible tempo and keep the grid the onsets agree with most."""
    level = (env - env.mean()) / (env.std() + 1e-9)
    peak = np.maximum(level, np.maximum(np.roll(level, 1), np.roll(level, -1)))
    options = []
    for bpm in _tempo_candidates(env, rate):
        beats = _pick_beats(env, 60 * rate / bpm)
        fit = peak[beats].mean() * np.exp(-0.5 * (np.log2(bpm / 105) / 0.7) ** 2)
        options.append((fit, bpm, beats))
    _, bpm, beats = max(options, key=lambda o: o[0])
    # Busy off-beats can make the tracker hop by half a beat mid-song. If one steady grid
    # explains the onsets nearly as well, the song has a steady tempo: use that instead.
    # (Songs that drift by 1% or more score below 0.7 here.)
    fit, grid = _steady_grid(peak, rate, bpm)
    return grid if fit > 0.75 * peak[beats].mean() else beats


def track_beats(stems):
    """Return (beat times, bpm). Beats extend past both ends of the clip."""
    rhythm = stems["drums"] + stems["bass"]
    y = rhythm if rms(stems["drums"]) > 0.1 * rms(stems["mix"]) else stems["mix"]
    y = librosa.resample(y, orig_sr=SR, target_sr=22050)
    env = librosa.onset.onset_strength(y=y, sr=22050, hop_length=256)
    beats = _best_beats(env, 22050 / 256) * 256 / 22050
    if len(beats) < 4:
        raise ValueError("Couldn't find a steady beat in this clip.")
    # Smooth frame jitter while still following gradual tempo drift.
    idx = np.arange(len(beats))
    smooth = np.array([
        np.polyval(np.polyfit(idx[a:b], beats[a:b], 1), i)
        for i in idx for a, b in [(max(0, i - 4), min(len(beats), i + 5))]
    ])
    step = float(np.median(np.diff(smooth)))
    end = len(stems["mix"]) / SR
    before = np.arange(smooth[0] - step, -step, -step)[::-1]
    after = np.arange(smooth[-1] + step, end + step, step)
    return np.concatenate([before, smooth, after]), 60.0 / step


def rescale(beats, scale, half_beat=False):
    """Count the same pulse at twice, half, ... the speed. Scale is a power of two."""
    while scale > 1:
        beats, scale = np.insert(beats, np.arange(1, len(beats)), (beats[:-1] + beats[1:]) / 2), scale / 2
    while scale < 1:
        beats, scale = beats[::2], scale * 2
    if half_beat:
        beats = np.concatenate([[1.5 * beats[0] - 0.5 * beats[1]], (beats[:-1] + beats[1:]) / 2,
                                [1.5 * beats[-1] - 0.5 * beats[-2]]])
    return beats


def fussiness(notes):
    """Share of notes that start or stop off the eighth-note grid."""
    if not notes:
        return 0.0
    return float(np.mean([(n[0] * 2) % 1 != 0 or ((n[0] + n[1]) * 2) % 1 != 0 for n in notes]))


def readable_scale(notes, beats, bpm):
    """2 if the melody is mostly sixteenths, so it reads better as eighths at double tempo."""
    return 2.0 if bpm * 2 <= 200 and fussiness(quantize(notes, beats)) > 0.5 else 1.0


def to_beats(times, beats):
    return np.interp(times, beats, np.arange(len(beats)))


def absorb_slides(notes):
    """Fold a quick slide into the note it leads to, keeping the slide's start time."""
    out = list(notes)
    for i in range(len(out) - 2, -1, -1):
        (s, e, p, a), n = out[i], out[i + 1]
        if e - s < 0.12 and n[0] - e < 0.04 and 0 < abs(p - n[2]) <= 2 and n[1] - n[0] > 1.5 * (e - s):
            out[i:i + 2] = [(s, n[1], n[2], max(a, n[3]))]
    return out


def _position_cost(grid):
    """How unusual it is to start a note here: on the beat, on the 'and', or on a sixteenth."""
    frac = grid % 1
    return np.where(frac == 0, 0.0, np.where(frac == 0.5, 0.5, 2.5))


def _place(x, lengths, spread):
    """Choose grid positions for all onsets together. Returns (cost, [(note index, position)]).

    Each note pays for its distance from the grid, for changing the gap since the previous
    note, and for awkward positions. Very short notes may be left out, at a price.
    """
    reach = np.arange(-2, 3) * SMALLEST
    grids = [np.round(v / SMALLEST) * SMALLEST + reach for v in x]
    drop = [2.5 + 20 * d if d < 0.16 else np.inf for d in lengths]
    skipped = np.concatenate([[0], np.cumsum(drop)])
    best, back = [], []
    for i, v in enumerate(x):
        own = 0.5 * ((v - grids[i]) / spread) ** 2 + _position_cost(grids[i]) + 1e6 * (grids[i] < 0)
        arrive, came = np.full(5, skipped[i]), [None] * 5
        for j in range(max(0, i - 3), i):
            dropped = sum(drop[j + 1:i])
            if not np.isfinite(dropped):
                continue
            gap = grids[i][:, None] - grids[j][None, :]
            stretch = np.minimum(0.5 * ((gap - (v - x[j])) / spread) ** 2, 6)
            # A sixteenth right after its neighbour is an ordinary run, not a stray.
            run = np.where((gap == SMALLEST) & (v - x[j] < 0.36), -0.8, 0)
            total = best[j][None, :] + stretch + run + dropped + np.where(gap <= 0, 1e6, 0)
            k = total.argmin(1)
            for g in range(5):
                if total[g, k[g]] < arrive[g]:
                    arrive[g], came[g] = total[g, k[g]], (j, int(k[g]))
        best.append(own + arrive)
        back.append(came)
    cost, i, g = min((best[i].min() + sum(drop[i + 1:]), i, int(best[i].argmin())) for i in range(len(x)))
    path = []
    at = (i, g)
    while at:
        path.append((at[0], float(grids[at[0]][at[1]])))
        at = back[at[0]][at[1]]
    return cost, path[::-1]


def _release(on, end, limit):
    """Where a note stops: hold through breaths, and keep real rests simple."""
    gap = limit - max(end, on)
    if gap < 0.75 or limit - on <= 0.5:
        return limit
    # A real rest follows. Stop on a beat if one is close, else on an eighth.
    beat, half = np.ceil(end - 0.25), np.ceil(end * 2 - 0.5) / 2
    off = beat if beat > on else half
    return min(limit, max(off, np.floor(on * 2) / 2 + 0.5))


def quantize(notes, beats):
    """Return [(onset, duration, midi)] in beats, one voice, no overlaps."""
    notes = absorb_slides(notes)
    if not notes:
        return []
    starts = to_beats([n[0] for n in notes], beats)
    ends = to_beats([n[1] for n in notes], beats)
    spread = 0.045 / float(np.median(np.diff(beats)))  # typical human timing error, in beats
    lengths = [n[1] - n[0] for n in notes]
    # Singers sit consistently ahead of or behind the beat: remove that first.
    offsets = np.arange(-0.12, 0.121, 0.02) / float(np.median(np.diff(beats)))
    tries = [(_place(starts - o, lengths, spread)[0] + 2 * abs(o), o) for o in offsets]
    offset = min(tries)[1]
    path = _place(starts - offset, lengths, spread)[1]
    out = []
    for n, (i, on) in enumerate(path):
        end = ends[i] - offset
        limit = path[n + 1][1] if n + 1 < len(path) else max(on + 1, np.ceil(end - 0.25))
        out.append((on, float(_release(on, end, limit) - on), notes[i][2]))
    return out
