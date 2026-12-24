"""Build the online demo into site/.  python -m demo.build

GitHub Pages can't run the audio models, so this runs the real pipeline on the public-domain test
songs and saves the results. The page itself is web/index.html in demo mode.
"""
import base64
import json
import shutil
from pathlib import Path

import lameenc
import numpy as np
import soundfile as sf

from song2sheet.arrange import STYLES
from song2sheet.pipeline import transcribe
from tests.songs import SR, render

ROOT = Path(__file__).parent.parent
SITE = ROOT / "site"
URL = "https://leninperdomo.github.io/song2sheet/"
SONGS = {"ode": ("Ode to Joy", "broken"), "twinkle": ("Twinkle Twinkle", "broken"),
         "saints": ("When the Saints", "bass-chord"), "auralee": ("Aura Lee", "broken")}
ABOUT = "It listens to a song and writes a piano score for two hands."
KEEP = ("musicxml", "bpm", "bars", "key", "melody_source", "melody_raised", "melody", "left", "style")


def mp3(y):
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(128)
    encoder.set_in_sample_rate(SR)
    encoder.set_channels(1)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()
    return bytes(encoder.encode(pcm)) + bytes(encoder.flush())


def main():
    out = SITE / "songs"
    out.mkdir(parents=True, exist_ok=True)
    for name, (title, style) in SONGS.items():
        y, _ = render(name)
        wav = out / f"{name}.wav"
        sf.write(wav, y, SR)
        styles = {}
        for s in STYLES:
            r = transcribe(wav, style=s, title=title)
            styles[s] = {k: r[k] for k in KEEP} | {"midi": base64.b64encode(r["midi"]).decode()}
        wav.unlink()
        song = {"title": title, "style": style, "seconds": min(30, len(y) / SR), "styles": styles}
        (out / f"{name}.json").write_text(json.dumps(song, separators=(",", ":")), "utf-8")
        (out / f"{name}.mp3").write_bytes(mp3(y[:30 * SR]))
        print(title, r["key"], r["bpm"], r["bars"], "bars")

    page = (ROOT / "web/index.html").read_text("utf-8")
    picks = "\n      ".join(
        f'<label class="pick"><input type="radio" name="song" value="{name}"{" checked" * (i == 0)}>{title}</label>'
        for i, (name, (title, _)) in enumerate(SONGS.items()))
    tags = f"""<meta name="description" content="{ABOUT}">
<meta property="og:title" content="song2sheet">
<meta property="og:description" content="{ABOUT}">
<meta property="og:url" content="{URL}">
<meta property="og:image" content="{URL}score.jpg">
<title>"""
    for old, new in (('<html lang="en">', '<html lang="en" data-demo>'), ("<!--songs-->", picks),
                     ("<title>", tags)):
        if page.count(old) != 1:
            raise SystemExit(f"web/index.html should contain {old!r} exactly once")
        page = page.replace(old, new)
    (SITE / "index.html").write_text(page, "utf-8")
    shutil.copy(ROOT / "web/osmd.min.js", SITE)
    shutil.copy(ROOT / "docs/score.jpg", SITE)
    shutil.copytree(ROOT / "licenses", SITE / "licenses", dirs_exist_ok=True)
    (SITE / ".nojekyll").touch()


if __name__ == "__main__":
    main()
