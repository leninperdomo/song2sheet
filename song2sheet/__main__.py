import argparse
from pathlib import Path

from .arrange import STYLES
from .pipeline import transcribe

p = argparse.ArgumentParser(prog="song2sheet", description="Turn a short clip into a piano score.")
p.add_argument("audio")
p.add_argument("--start", type=float, default=0, help="clip start, in seconds")
p.add_argument("--seconds", type=float, default=30, help="clip length")
p.add_argument("--tempo-scale", type=float, choices=(.25, .5, 1, 2, 4), help="count the beat faster or slower (default: automatic)")
p.add_argument("--downbeat-shift", type=int, default=0, help="move barlines by this many beats")
p.add_argument("--half-beat", action="store_true", help="move the beat by half, if notes land between beats")
p.add_argument("--left-hand", choices=STYLES, help="accompaniment style (default: by tempo)")
p.add_argument("-o", "--out", default=".", help="output folder")
a = p.parse_args()
r = transcribe(a.audio, a.start, a.seconds, a.tempo_scale, a.downbeat_shift, a.half_beat, a.left_hand)
out = Path(a.out) / Path(a.audio).stem
out.parent.mkdir(parents=True, exist_ok=True)
Path(f"{out}.musicxml").write_text(r["musicxml"], "utf-8")
Path(f"{out}.mid").write_bytes(r["midi"])
print(f"{r['key']}, {r['bpm']} BPM, {r['bars']} bars, melody from {r['melody_source']}")
print(" | ".join(c["name"] for c in r["chords"]))
print(f"Wrote {out}.musicxml and {out}.mid")
