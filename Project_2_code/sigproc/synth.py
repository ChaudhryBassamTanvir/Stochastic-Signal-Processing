"""
Synthetic call scenes with exact ground truth.

Used to validate the detector against truth that does not depend on any detector:
frequency-modulated or tonal calls (with a weaker second harmonic) are placed at
known times and frequencies and buried in noise at a chosen SNR.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .channel import colored_noise


def synth_scene(fs, duration, rng, band, snr_db, n_calls=8, noise_kind="white"):
    """Return (signal, truth). truth = list of dicts with t0, t1, f_start, f_end,
    f_mean and shape.  snr_db is the wide-band SNR during the calls."""
    lo, hi = band
    w = hi - lo
    x = np.zeros(int(duration * fs))
    truth, cursor = [], 0.3
    for _ in range(n_calls):
        d = rng.uniform(0.3, 1.2)
        t0 = cursor + rng.uniform(0.4, 1.0)
        if t0 + d > duration - 0.3:
            break
        shape = rng.choice(["tonal", "up", "down"])
        f_a = rng.uniform(lo + 0.2 * w, hi - 0.2 * w)
        sweep = rng.uniform(0.2, 0.5) * w
        f_b = {"tonal": f_a, "up": f_a + sweep, "down": f_a - sweep}[shape]
        f_b = float(np.clip(f_b, lo + 0.05 * w, hi - 0.05 * w))
        m = int(d * fs)
        tt = np.arange(m) / fs
        phase = 2 * np.pi * np.cumsum(f_a + (f_b - f_a) * tt / d) / fs
        c = np.sin(phase)
        if 2 * max(f_a, f_b) < 0.9 * fs / 2:
            c += 0.4 * np.sin(2 * phase)
        c *= signal.windows.tukey(m, 0.3)
        i0 = int(t0 * fs)
        x[i0:i0 + m] += c
        truth.append(dict(t0=t0, t1=t0 + d, f_start=f_a, f_end=f_b,
                          f_mean=0.5 * (f_a + f_b), shape=str(shape)))
        cursor = t0 + d
    mask = np.zeros(len(x), bool)
    for c in truth:
        mask[int(c["t0"] * fs): int(c["t1"] * fs)] = True
    p_call = np.mean(x[mask] ** 2) if mask.any() else np.mean(x ** 2)
    noise = colored_noise(len(x), fs, noise_kind, rng)
    noise *= np.sqrt(p_call / 10 ** (snr_db / 10)) / np.std(noise)
    return x + noise, truth
