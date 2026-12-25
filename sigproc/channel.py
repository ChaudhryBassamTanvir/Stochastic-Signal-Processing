"""
Impairments for the Monte-Carlo study: additive noise, interference, multipath
and reverberation.  Propagation effects (multipath, reverberation) act on the
signal; noise and interference are added at the receiver.

Every function takes a NumPy random generator so that experiments are
reproducible.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

NOISE_KINDS = {"white": 0.0, "pink": 1.0, "ambient": 1.7, "brown": 2.0}  # power ~ f^-beta


def colored_noise(n, fs, kind, rng) -> np.ndarray:
    """Unit-variance noise whose power spectrum falls as f^-beta."""
    w = rng.standard_normal(n)
    beta = NOISE_KINDS[kind]
    if beta == 0:
        return w
    X = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]
    y = np.fft.irfft(X * f ** (-beta / 2), n)
    return y / np.std(y)


def _scale_to_power(y, power):
    return y * np.sqrt(power / (np.mean(y ** 2) + 1e-30))


def add_noise(x, snr_db, rng, ref_power, fs, kind="white"):
    """Add noise so that ref_power / noise_power = snr_db."""
    n = colored_noise(len(x), fs, kind, rng)
    return x + _scale_to_power(n, ref_power / 10 ** (snr_db / 10))


def tonal_interference(n, fs, rng, band, n_tones=2):
    """Narrow-band tones (ship / sonar like) inside the call band, with slow drift."""
    t = np.arange(n) / fs
    y = np.zeros(n)
    for _ in range(n_tones):
        f0, ph = rng.uniform(*band), rng.uniform(0, 2 * np.pi)
        y += np.sin(2 * np.pi * f0 * t + ph + 3 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t))
    return y


def impulsive_interference(n, fs, rng, rate=8.0):
    """Broadband clicks (snapping shrimp like) arriving as a Poisson process."""
    y = np.zeros(n)
    k = rng.poisson(rate * n / fs)
    if k == 0:
        return y
    idx = rng.integers(0, n, k)
    y[idx] = rng.exponential(1.0, k) * rng.choice([-1, 1], k)
    sig = max(1.0, 1e-4 * fs)
    u = np.arange(-int(6 * sig), int(6 * sig) + 1)
    pulse = -u * np.exp(-0.5 * (u / sig) ** 2)
    return np.convolve(y, pulse, mode="same")


def chirp_interference(n, fs, rng, band, power, n_events=5):
    """Other callers: random FM sweeps in the call band at random times."""
    y = np.zeros(n)
    amp = np.sqrt(2 * power)
    for _ in range(n_events):
        d = rng.uniform(0.2, 0.8)
        m = int(d * fs)
        if m >= n:
            continue
        i0 = rng.integers(0, n - m)
        tt = np.arange(m) / fs
        c = signal.chirp(tt, rng.uniform(*band), d, rng.uniform(*band))
        y[i0:i0 + m] += amp * c * signal.windows.tukey(m, 0.3)
    return y


def multipath(x, fs, rng, n_paths=3, max_delay=0.1, decay_db_per_100ms=6.0):
    """Direct path plus `n_paths` discrete echoes with random delays and gains."""
    h = np.zeros(int(max_delay * fs) + 2)
    h[0] = 1.0
    tau = rng.uniform(0.002, max_delay, n_paths)
    g = rng.uniform(0.3, 1.0, n_paths) * 10 ** (-decay_db_per_100ms * tau / 0.1 / 20)
    for ti, gi in zip(tau, g):
        h[int(ti * fs)] += gi * rng.choice([-1.0, 1.0])
    y = signal.fftconvolve(x, h)[: len(x)]
    return _scale_to_power(y, np.mean(x ** 2))


def reverberation(x, fs, rng, rt60=0.5, drr_db=0.0):
    """Diffuse exponentially decaying tail (RT60) with a given direct-to-reverberant ratio."""
    L = int(1.2 * rt60 * fs) + 2
    t = np.arange(L) / fs
    tail = rng.standard_normal(L) * np.exp(-6.9078 * t / rt60)
    tail[0] = 0.0
    tail *= 10 ** (-drr_db / 20) / np.sqrt(np.sum(tail ** 2))
    tail[0] = 1.0
    y = signal.fftconvolve(x, tail)[: len(x)]
    return _scale_to_power(y, np.mean(x ** 2))


def apply_scenario(x, fs, spec: dict, rng, ref_power: float, band) -> np.ndarray:
    """Apply the impairments listed in `spec` to x.

    spec keys (all optional): multipath{...}, reverb{...}, tone_sir_db,
    impulse_sir_db, chirp_sir_db, noise_snr_db, noise_kind."""
    y = x.copy()
    if spec.get("multipath"):
        y = multipath(y, fs, rng, **spec["multipath"])
    if spec.get("reverb"):
        y = reverberation(y, fs, rng, **spec["reverb"])
    if spec.get("tone_sir_db") is not None:
        y += _scale_to_power(tonal_interference(len(y), fs, rng, band),
                             ref_power / 10 ** (spec["tone_sir_db"] / 10))
    if spec.get("impulse_sir_db") is not None:
        y += _scale_to_power(impulsive_interference(len(y), fs, rng),
                             ref_power / 10 ** (spec["impulse_sir_db"] / 10))
    if spec.get("chirp_sir_db") is not None:
        y += chirp_interference(len(y), fs, rng, band,
                                ref_power / 10 ** (spec["chirp_sir_db"] / 10))
    if spec.get("noise_snr_db") is not None:
        y = add_noise(y, spec["noise_snr_db"], rng, ref_power, fs, spec.get("noise_kind", "white"))
    return y
