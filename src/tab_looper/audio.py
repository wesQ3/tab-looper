"""Reading and writing audio through ffmpeg."""
import shutil
import subprocess
import wave

import numpy as np


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found. Install it and make sure it is on your PATH.")
    return exe


def load(path, sr=22050):
    """Decode any audio file to mono float32 at `sr`."""
    r = subprocess.run([_ffmpeg(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        raise RuntimeError(f"Could not read {path}: {r.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(r.stdout, np.float32)


def save_wav(path, x, sr=44100):
    x = np.atleast_2d(np.clip(x, -1, 1).T).T
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def save_mp3(path, x, sr=44100, bitrate="112k"):
    x = np.atleast_2d(np.clip(x, -1, 1).T).T.astype("<f4")
    r = subprocess.run([_ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(x.shape[1]),
                        "-i", "-", "-c:a", "libmp3lame", "-b:a", bitrate, str(path)],
                       input=x.tobytes(), capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace").strip())
