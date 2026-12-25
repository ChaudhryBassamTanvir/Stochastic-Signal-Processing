
"""
Spectrogram, noise-floor estimation and detection statistics.

Pipeline:
    1. Power spectrogram using a Hann window.
    2. Robust frequency-dependent noise-floor estimation.
    3. Spectral whitening.
    4. Band-specific detection statistic.
    5. Background-based robust normalization.
    6. Automatic frequency-band estimation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass
class Features:
    """Time-frequency representation of one recording."""

    f: np.ndarray
    t: np.ndarray
    S: np.ndarray
    N: np.ndarray
    W: np.ndarray
    hop: float
    fs: int
    nperseg: int


def nperseg_from_seconds(win_s: float, fs: int) -> int:
    """Convert window duration to a power-of-two sample length."""

    return int(
        2 ** np.round(np.log2(max(win_s * fs, 16)))
    )


def spectrogram_power(x, fs, nperseg, overlap=0.75):
    """Compute the power spectral density spectrogram."""

    x = np.asarray(x, dtype=float)

    if len(x) < 2:
        raise ValueError("Audio signal is too short.")

    nperseg = min(nperseg, len(x))
    noverlap = min(int(nperseg * overlap), nperseg - 1)

    f, t, S = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
        scaling="density",
        mode="psd",
    )

    hop = (nperseg - noverlap) / fs

    return f, t, S, hop


def noise_floor(S: np.ndarray, q: float = 0.3) -> np.ndarray:
    """Estimate frequency-dependent background noise power."""

    q = float(np.clip(q, 0.01, 0.49))

    N = np.quantile(S, q, axis=1)
    N = N / (-np.log1p(-q))

    floor = max(float(np.max(S)) * 1e-12, 1e-20)

    return np.maximum(N, floor)


def compute_features(
    x,
    fs,
    win_s=0.04,
    overlap=0.75,
    noise_q=0.3,
    preproc="none",
) -> Features:
    """Compute spectrogram and noise-whitened features."""

    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)

    nperseg = min(
        nperseg_from_seconds(win_s, fs),
        len(x),
    )

    f, t, S, hop = spectrogram_power(
        x, fs, nperseg, overlap
    )

    N = noise_floor(S, noise_q)

    if preproc == "specsub":
        Sc = np.maximum(
            S - N[:, None],
            0.1 * S,
        )

    elif preproc == "none":
        Sc = S

    else:
        raise ValueError(
            f"Unknown preprocessing method: {preproc}"
        )

    W = Sc / N[:, None]

    return Features(
        f=f,
        t=t,
        S=S,
        N=N,
        W=W,
        hop=hop,
        fs=fs,
        nperseg=nperseg,
    )


def band_statistic(
    W,
    f,
    band,
    stat="mean",
    topk_frac=0.1,
) -> np.ndarray:
    """Compute the detection statistic in the selected band."""

    mask = (f >= band[0]) & (f <= band[1])

    if not np.any(mask):
        raise ValueError(
            f"No frequency bins inside band {band}"
        )

    Wb = W[mask]

    if stat == "mean":

        D = Wb.mean(axis=0)

    elif stat == "max":

        D = Wb.max(axis=0)

    elif stat == "topk":

        k = max(
            1,
            int(np.ceil(topk_frac * Wb.shape[0])),
        )

        k = min(k, Wb.shape[0])

        D = np.partition(
            Wb, -k, axis=0
        )[-k:].mean(axis=0)

    else:

        raise ValueError(
            f"Unknown detection statistic: {stat}"
        )

    return 10 * np.log10(
        np.maximum(D, 1e-12)
    )


def robust_z(
    D: np.ndarray,
    floor_db: float = 0.5,
    background_q: float = 0.35,
) -> np.ndarray:
    """
    Background-based robust standardization.

    Estimate the background location and scale from
    lower-energy frames rather than the complete recording.

    This reduces contamination of background statistics
    when vocal activity occupies a substantial duration.

    The resulting score is a robust detection statistic,
    not a calibrated Gaussian probability.
    """

    D = np.asarray(D, dtype=float)

    valid = D[np.isfinite(D)]

    if valid.size == 0:
        return np.zeros_like(D)

    background_q = float(
        np.clip(background_q, 0.1, 0.5)
    )

    cutoff = np.quantile(
        valid, background_q
    )

    background = valid[valid <= cutoff]

    if background.size < 10:
        background = valid

    m = np.median(background)

    mad = np.median(
        np.abs(background - m)
    )

    s = max(
        1.4826 * mad,
        floor_db,
    )

    z = (D - m) / s

    return np.nan_to_num(
        z,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def auto_band(
    feat: Features,
    fmin: float = 20.0,
    drop_db: float = 12.0,
    min_excess_db: float = 3.0,
    pad: float = 0.15,
):
    """
    Estimate the dominant vocal frequency band using
    spectral contrast and absolute spectral power.
    """

    Wdb = 10 * np.log10(
        np.maximum(feat.W, 1e-12)
    )

    contrast = np.percentile(
        Wdb, 95, axis=1
    )

    power = np.percentile(
        feat.S, 95, axis=1
    )

    power_db = 10 * np.log10(
        np.maximum(power, 1e-20)
    )

    power_db -= np.max(power_db)

    # Suppress bins with negligible absolute energy.
    score = contrast + 0.25 * power_db

    # Smooth neighbouring frequency bins.
    kernel = np.ones(5) / 5

    score = np.convolve(
        score, kernel, mode="same"
    )

    score = np.where(
        feat.f >= fmin,
        score,
        -np.inf,
    )

    k = int(np.argmax(score))

    threshold = max(
        min_excess_db,
        score[k] - drop_db,
    )

    lo = hi = k

    while lo > 0 and score[lo - 1] >= threshold:
        lo -= 1

    while (
        hi < len(score) - 1
        and score[hi + 1] >= threshold
    ):
        hi += 1

    df = feat.f[1] - feat.f[0]

    f_lo = feat.f[lo]
    f_hi = feat.f[hi]

    width = max(
        f_hi - f_lo,
        4 * df,
    )

    lower = max(
        fmin,
        f_lo - pad * width,
    )

    upper = min(
        feat.f[-1],
        f_hi + pad * width,
    )

    return float(lower), float(upper)
