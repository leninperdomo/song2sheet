"""Local web app.  python -m song2sheet.server"""
import base64
import tempfile
import threading
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from .pipeline import transcribe

MAX_BYTES = 60 * 1024 * 1024
TYPES = {".mp3", ".wav", ".flac", ".ogg"}
app = FastAPI()
one_at_a_time = threading.Lock()  # separation already uses every core


@app.post("/api/transcribe")
def run(file: UploadFile = File(...), start: float = Form(0, ge=0),
        seconds: float = Form(30, ge=4, le=60), tempo_scale: Literal["auto", "0.25", "0.5", "1", "2", "4"] = Form("auto"),
        downbeat_shift: int = Form(0, ge=0, le=3), half_beat: bool = Form(False),
        style: Literal["auto", "held", "bass-chord", "broken"] = Form("auto")):
    name = Path(file.filename or "song")
    if name.suffix.lower() not in TYPES:
        raise HTTPException(400, "Use an MP3, WAV, FLAC or OGG file.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That file is over 60 MB.")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"clip{name.suffix.lower()}"
        path.write_bytes(data)
        try:
            with one_at_a_time:
                r = transcribe(path, start, seconds,
                               None if tempo_scale == "auto" else float(tempo_scale),
                               downbeat_shift, half_beat, None if style == "auto" else style,
                               title=name.stem)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:
            if type(e).__name__ == "LibsndfileError":
                raise HTTPException(422, "That file couldn't be read as audio.") from e
            raise
    r["midi"] = base64.b64encode(r["midi"]).decode()
    return {k: v for k, v in r.items() if k not in ("raw_notes", "chord_times", "beat_times")}


app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "web", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
