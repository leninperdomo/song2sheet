"""Load a clip and split it into stems with Demucs (cached on disk)."""
import hashlib
import tempfile
from pathlib import Path

import librosa
import numpy as np

SR = 44100
STEMS = ("drums", "bass", "other", "vocals")
CACHE = Path(tempfile.gettempdir()) / "song2sheet-cache"
_model = None


def load_clip(path, start=0.0, seconds=30.0):
    """Return a (2, samples) float32 array at 44.1 kHz."""
    y, _ = librosa.load(path, sr=SR, mono=False, offset=start, duration=seconds)
    y = np.atleast_2d(y)
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    y = y[:2].astype(np.float32)
    if y.shape[1] < SR * 4:
        raise ValueError("The clip is under 4 seconds. Pick a longer clip or an earlier start.")
    if np.abs(y).max() < 1e-4:
        raise ValueError("The clip is silent.")
    return y


def separate(clip):
    """Return {stem: mono array}, plus 'mix'."""
    global _model
    key = hashlib.sha1(clip.tobytes()).hexdigest()[:20]
    cached = CACHE / f"{key}.npz"
    if cached.exists():
        with np.load(cached) as z:
            return {k: z[k] for k in z.files}

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if _model is None:
        _model = get_model("htdemucs").eval()
    x = torch.from_numpy(clip)
    mean, std = x.mean(), x.std() + 1e-8
    with torch.no_grad():
        out = apply_model(_model, ((x - mean) / std)[None], shifts=0, device="cpu")[0]
    out = (out * std + mean).mean(1).numpy()
    stems = {name: out[_model.sources.index(name)] for name in STEMS}
    stems["mix"] = clip.mean(0)

    CACHE.mkdir(exist_ok=True)
    np.savez(cached, **stems)
    return stems


def rms(y):
    return float(np.sqrt(np.mean(np.square(y))))
