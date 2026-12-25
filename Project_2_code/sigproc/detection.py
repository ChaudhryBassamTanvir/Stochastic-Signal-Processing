"""
Call detection (hysteresis threshold on a robust band statistic) and per-call
spectral feature extraction.
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from .spectral import (Features, auto_band, band_statistic, compute_features,
                       robust_z)


@dataclass
class DetectorParams:
    win_s: float = 0.04        # STFT window length in seconds
    overlap: float = 0.75
    stat: str = "mean"         # 'mean' | 'max' | 'topk'
    preproc: str = "none"      # 'none' | 'specsub'
    k_high: float = 6.0        # a call must exceed this z-score somewhere
    k_low: float = 3.0         # ... and its edges are where z falls below this
    min_dur: float = 0.10      # shortest accepted call (s)
    max_gap: float = 0.10      # gaps shorter than this merge two segments (s)
    noise_q: float = 0.3       # quantile used for the noise floor

    def replace(self, **kw) -> "DetectorParams":
        return dataclasses.replace(self, **kw)


@dataclass
class Call:
    """Measured characteristics of one call."""
    index: int
    start: float
    end: float
    duration: float
    f_peak: float          # peak of the call's mean spectrum (Hz)
    f_centroid: float      # spectral centroid of the excess power (Hz)
    bw10: float            # -10 dB bandwidth (Hz)
    f_low20: float         # lower / upper edge at -20 dB (Hz)
    f_high20: float
    f_start: float         # start / end of the frequency contour (Hz)
    f_end: float
    slope: float           # linear contour slope (Hz/s)
    sweep_range: float     # 5-95 % range of the contour (Hz)
    r2: float              # quality of the linear contour fit
    shape: str             # tonal / upsweep / downsweep / frequency-modulated
    n_harm: int            # harmonics above the fundamental
    peak_db: float         # peak of the mean spectrum above noise (dB)
    mean_db: float         # mean whitened power in the -10 dB band (dB)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    calls: list
    segments: list
    feat: Features
    z: np.ndarray
    band: tuple
    params: DetectorParams

    @property
    def n_calls(self) -> int:
        return len(self.segments)


# ---------------------------------------------------------------- segmentation
def hysteresis_segments(z, t, hop, k_high, k_low, min_dur, max_gap):
    """Contiguous runs of z > k_low that contain a peak above k_high; runs closer
    than max_gap are merged; runs shorter than min_dur are dropped."""
    if len(z) == 0:
        return []
    above = (z > k_low).astype(np.int8)
    d = np.diff(np.concatenate(([0], above, [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = [(s, e) for s, e in zip(starts, ends) if z[s:e].max() > k_high]
    merged = []
    for s, e in runs:
        if merged and (t[s] - t[merged[-1][1] - 1] - hop) <= max_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    segs = []
    for s, e in merged:
        t0, t1 = max(t[s] - hop / 2, 0.0), t[e - 1] + hop / 2
        if t1 - t0 >= min_dur:
            segs.append((float(t0), float(t1)))
    return segs


# ---------------------------------------------------------------- measurement
def _parabolic(y, k, f):
    if 0 < k < len(y) - 1:
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2 * b + c
        if den != 0:
            return f[k] + 0.5 * (a - c) / den * (f[1] - f[0])
    return f[k]


def _edges(y_db, k, level, f):
    lo = hi = k
    while lo > 0 and y_db[lo - 1] >= level:
        lo -= 1
    while hi < len(y_db) - 1 and y_db[hi + 1] >= level:
        hi += 1
    return f[lo], f[hi]


def extract_call(feat: Features, t0: float, t1: float, band, index: int = 1) -> Call:
    """Spectral characteristics of the segment [t0, t1]."""
    fr = (feat.t >= t0) & (feat.t <= t1)
    if fr.sum() == 0:
        fr = np.zeros_like(fr)
        fr[np.argmin(np.abs(feat.t - 0.5 * (t0 + t1)))] = True
    Wc = feat.W[:, fr]
    Wm = Wc.mean(axis=1)
    Wm_db = 10 * np.log10(Wm + 1e-12)
    lo_a, hi_a = max(20.0, 0.5 * band[0]), min(0.98 * feat.f[-1], 1.5 * band[1])
    idx = np.flatnonzero((feat.f >= lo_a) & (feat.f <= hi_a))
    f, y, ym = feat.f[idx], Wm_db[idx], Wm[idx]
    k = int(np.argmax(y))
    f_peak = float(_parabolic(y, k, f))
    peak_db = float(y[k])
    w = np.maximum(ym - 1.0, 0)
    f_cent = float((f * w).sum() / w.sum()) if w.sum() > 0 else f_peak
    a10, b10 = _edges(y, k, peak_db - 10, f)
    a20, b20 = _edges(y, k, peak_db - 20, f)
    in_band = (f >= a10) & (f <= b10)
    mean_db = float(10 * np.log10(ym[in_band].mean() + 1e-12))
    # frequency contour: strongest bin in every frame inside the -20 dB range
    sel = (feat.f >= a20) & (feat.f <= b20)
    tt = feat.t[fr]
    if fr.sum() >= 3 and sel.sum() >= 1:
        cont = feat.f[sel][np.argmax(Wc[sel], axis=0)]
        if len(cont) >= 3:
            cont = signal.medfilt(cont, 3)
        n20 = max(1, int(round(0.2 * len(cont))))
        f_start, f_end = float(np.median(cont[:n20])), float(np.median(cont[-n20:]))
        p5, p95 = np.percentile(cont, [5, 95])
        sweep = float(p95 - p5)
        if len(cont) >= 3 and np.ptp(tt) > 0:
            slope, icpt = np.polyfit(tt, cont, 1)
            ss_res = np.sum((cont - (slope * tt + icpt)) ** 2)
            ss_tot = np.sum((cont - cont.mean()) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        else:
            slope, r2 = 0.0, 0.0
    else:
        f_start = f_end = f_peak
        sweep, slope, r2 = 0.0, 0.0, 0.0
    df = feat.f[1] - feat.f[0]
    if sweep < max(3 * df, 0.05 * f_peak):
        shape = "tonal"
    elif r2 > 0.6:
        shape = "upsweep" if slope > 0 else "downsweep"
    else:
        shape = "frequency-modulated"
    n_harm = 0
    for m in range(2, 7):
        fh = m * f_peak
        if fh >= 0.95 * feat.f[-1]:
            break
        s = (feat.f >= 0.97 * fh) & (feat.f <= 1.03 * fh)
        if s.any() and Wm_db[s].max() > 3.0:
            n_harm += 1
    return Call(index=index, start=float(t0), end=float(t1), duration=float(t1 - t0),
                f_peak=f_peak, f_centroid=f_cent, bw10=float(b10 - a10),
                f_low20=float(a20), f_high20=float(b20), f_start=f_start,
                f_end=f_end, slope=float(slope), sweep_range=sweep, r2=r2,
                shape=shape, n_harm=int(n_harm), peak_db=peak_db, mean_db=mean_db)


# ---------------------------------------------------------------- public API
def estimate_band(x, fs, params: DetectorParams | None = None):
    p = params or DetectorParams()
    feat = compute_features(x, fs, p.win_s, p.overlap, p.noise_q, "none")
    return auto_band(feat)


def detect(x, fs, params: DetectorParams | None = None, band=None,
           extract: bool = True, feat: Features | None = None) -> DetectionResult:
    """Detect calls in x.  Pass `feat` to reuse a precomputed spectrogram."""
    p = params or DetectorParams()
    if feat is None:
        feat = compute_features(x, fs, p.win_s, p.overlap, p.noise_q, p.preproc)
    if band is None:
        band = auto_band(feat)
    z = robust_z(band_statistic(feat.W, feat.f, band, p.stat))
    segs = hysteresis_segments(z, feat.t, feat.hop, p.k_high, p.k_low, p.min_dur, p.max_gap)
    calls = [extract_call(feat, a, b, band, i + 1) for i, (a, b) in enumerate(segs)] if extract else []
    return DetectionResult(calls=calls, segments=segs, feat=feat, z=z, band=tuple(band), params=p)
