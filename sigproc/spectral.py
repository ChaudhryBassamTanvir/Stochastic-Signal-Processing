"""
Spectrogram, noise-floor estimation and detection statistics.

Pipeline used by the call detector
    1. power spectrogram S(f, t)                         (Hann window, 75 % overlap)
    2. robust noise floor N(f) per frequency bin         (low quantile over time)
    3. "whitened" spectrogram W = S / N                  (about 1, i.e. 0 dB, for noise)
    4. band statistic D(t) over the call band            (mean, max or top-k of W)
    5. robust z-score of D(t)                            (median / MAD), thresholded later
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass
class Features:
    """Time-frequency representation of one recording."""
    f: np.ndarray          # (F,) frequency axis in Hz
    t: np.ndarray          # (T,) frame-centre times in s
    S: np.ndarray          # (F, T) power spectral density
    N: np.ndarray          # (F,) noise-floor estimate
    W: np.ndarray          # (F, T) whitened power (about 1 for noise only)
    hop: float             # frame hop in s
    fs: int
    nperseg: int


def nperseg_from_seconds(win_s: float, fs: int) -> int:
    """Window length in samples (power of two) for a window of about `win_s` seconds."""
    return int(2 ** np.round(np.log2(max(win_s * fs, 16))))


def spectrogram_power(x, fs, nperseg, overlap=0.75):
    noverlap = int(nperseg * overlap)
    f, t, S = signal.spectrogram(x, fs=fs, window="hann", nperseg=nperseg,
                                 noverlap=noverlap, detrend=False,
                                 scaling="density", mode="psd")
    return f, t, S, (nperseg - noverlap) / fs


def noise_floor(S: np.ndarray, q: float = 0.3) -> np.ndarray:
    """Noise power per bin.  For noise-only frames the power is exponentially
    distributed, whose q-quantile is -ln(1-q) times the mean; calls occupy only a
    minority of frames, so a low quantile is a robust estimate of the noise mean."""
    return np.quantile(S, q, axis=1) / (-np.log1p(-q)) + 1e-20


def compute_features(x, fs, win_s=0.04, overlap=0.75, noise_q=0.3,
                     preproc="none") -> Features:
    """preproc: 'none' or 'specsub' (spectral subtraction of the noise floor)."""
    nperseg = nperseg_from_seconds(win_s, fs)
    f, t, S, hop = spectrogram_power(x - np.mean(x), fs, nperseg, overlap)
    N = noise_floor(S, noise_q)
    Sc = np.maximum(S - N[:, None], 0.1 * S) if preproc == "specsub" else S
    return Features(f=f, t=t, S=S, N=N, W=Sc / N[:, None], hop=hop, fs=fs, nperseg=nperseg)


def band_statistic(W, f, band, stat="mean", topk_frac=0.1) -> np.ndarray:
    """Detection statistic D(t) in dB over the call band.
    mean : average whitened power (energy detector)
    max  : strongest bin (good for narrow-band tonal calls)
    topk : average of the strongest `topk_frac` of the bins."""
    Wb = W[(f >= band[0]) & (f <= band[1])]
    if stat == "mean":
        D = Wb.mean(axis=0)
    elif stat == "max":
        D = Wb.max(axis=0)
    elif stat == "topk":
        k = max(1, int(np.ceil(topk_frac * Wb.shape[0])))
        D = np.partition(Wb, -k, axis=0)[-k:].mean(axis=0)
    else:
        raise ValueError(f"unknown statistic {stat!r}")
    return 10 * np.log10(D + 1e-12)


def robust_z(D: np.ndarray, floor_db: float = 0.5) -> np.ndarray:
    """Robust standardisation: (D - median) / (1.4826 MAD), MAD floored at `floor_db`."""
    m = np.median(D)
    s = max(1.4826 * np.median(np.abs(D - m)), floor_db)
    return (D - m) / s


def auto_band(feat: Features, fmin: float = 20.0, drop_db: float = 12.0,
              min_excess_db: float = 3.0, pad: float = 0.15):
    """Find the frequency band where the calls live: the contiguous region around
    the strongest bin whose 95th-percentile whitened power is within `drop_db` of
    the maximum (and at least `min_excess_db` above the noise)."""
    Wdb = 10 * np.log10(feat.W + 1e-12)
    score = np.percentile(Wdb, 95, axis=1)
    score = np.convolve(score, np.ones(5) / 5, mode="same")
    score = np.where(feat.f >= fmin, score, -np.inf)
    k = int(np.argmax(score))
    thr = max(min_excess_db, score[k] - drop_db)
    lo = hi = k
    while lo > 0 and score[lo - 1] >= thr:
        lo -= 1
    while hi < len(score) - 1 and score[hi + 1] >= thr:
        hi += 1
    df = feat.f[1] - feat.f[0]
    f_lo, f_hi = feat.f[lo], feat.f[hi]
    width = max(f_hi - f_lo, 4 * df)
    return (float(max(fmin, f_lo - pad * width)), float(min(feat.f[-1], f_hi + pad * width)))
