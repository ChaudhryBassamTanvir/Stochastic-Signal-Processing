"""
Audio input utilities.

Reads MP3 / M4A / WAV / FLAC ... into a mono NumPy array.  Decoding is done by
FFmpeg (a copy of FFmpeg is installed automatically by the `imageio-ffmpeg`
package, so nothing has to be installed on Windows by hand).  The decoded signal
is cached as a WAV file in `.cache/` so that repeated runs are fast.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile


@dataclass
class Audio:
    """A mono audio signal: float samples in [-1, 1] and the sampling rate."""
    samples: np.ndarray
    fs: int
    path: str = ""

    @property
    def duration(self) -> float:
        return len(self.samples) / self.fs

    @property
    def time(self) -> np.ndarray:
        return np.arange(len(self.samples)) / self.fs


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:          # fall back to an FFmpeg already on the PATH
        return "ffmpeg"


def load_audio(path: str | Path, fs: int | None = None,
               cache_dir: str | Path = ".cache") -> Audio:
    """Load an audio file as mono float64.

    path : audio file (.mp3, .m4a, .wav, ...)
    fs   : resample to this rate (Hz); None keeps the native sampling rate.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path.resolve()}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = path.stat()
    wav = cache_dir / f"{path.stem}_{st.st_size}_{int(st.st_mtime)}_{fs or 'native'}.wav"
    if not wav.exists():
        cmd = [_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
               "-vn", "-ac", "1"]
        if fs:
            cmd += ["-ar", str(int(fs))]
        cmd += ["-acodec", "pcm_f32le", str(wav)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not wav.exists():
            raise RuntimeError(f"FFmpeg could not decode {path.name}:\n{res.stderr}")
    rate, data = wavfile.read(wav)
    data = data.astype(np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return Audio(samples=data, fs=int(rate), path=str(path))
