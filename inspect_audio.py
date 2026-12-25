"""
Step 1: look at the recordings before analysing them.

    python inspect_audio.py CallSamples.mp3 myown_record.m4a

Prints sampling rate, duration, level and a rough SNR for each file and saves a
waveform + spectrogram picture to results/inspect_<name>.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from sigproc.audio_io import load_audio


def inspect(path: str, outdir: Path) -> None:
    a = load_audio(path)
    x, fs = a.samples, a.fs
    frame = max(int(0.02 * fs), 1)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)) + 1e-12
    floor, loud = np.percentile(rms, 10), np.percentile(rms, 95)
    print(f"\n=== {Path(path).name} ===")
    print(f"sampling rate      : {fs} Hz   (Nyquist {fs/2:.0f} Hz)")
    print(f"duration           : {a.duration:.2f} s   ({len(x)} samples)")
    print(f"peak amplitude     : {np.max(np.abs(x)):.4f}")
    print(f"RMS level          : {20*np.log10(np.sqrt(np.mean(x**2))+1e-12):.1f} dBFS")
    print(f"DC offset          : {np.mean(x):.2e}")
    print(f"noise floor (10 %) : {20*np.log10(floor):.1f} dBFS (20 ms frames)")
    print(f"loud frames (95 %) : {20*np.log10(loud):.1f} dBFS")
    print(f"rough SNR          : {20*np.log10(loud/floor):.1f} dB")
    f, t, S = signal.spectrogram(x, fs, nperseg=2048, noverlap=1536)
    mean_psd = S.mean(axis=1)
    print(f"strongest frequency: {f[np.argmax(mean_psd)]:.0f} Hz")
    cum = np.cumsum(mean_psd) / mean_psd.sum()
    print(f"90 % of energy below: {f[np.searchsorted(cum, 0.9)]:.0f} Hz")

    outdir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(a.time, x, lw=0.4)
    ax[0].set_ylabel("Amplitude"); ax[0].set_title(Path(path).name)
    ax[1].pcolormesh(t, f, 10 * np.log10(S + 1e-14), shading="auto", cmap="magma")
    ax[1].set_ylabel("Frequency (Hz)"); ax[1].set_xlabel("Time (s)")
    fig.tight_layout()
    out = outdir / f"inspect_{Path(path).stem}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"figure saved       : {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    for f in args.files:
        inspect(f, Path(args.out))
