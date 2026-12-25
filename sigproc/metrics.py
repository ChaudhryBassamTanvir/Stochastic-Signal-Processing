"""Matching of detected calls with reference calls and detection scores."""
from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match_segments(ref, det, min_iou: float = 0.3):
    """Greedy one-to-one matching by temporal intersection-over-union.
    Returns (matches, tp, fp, fn) with matches = [(ref_idx, det_idx, iou), ...]."""
    pairs = sorted(((iou(r, d), i, j) for i, r in enumerate(ref)
                    for j, d in enumerate(det) if iou(r, d) >= min_iou), reverse=True)
    used_r, used_d, matches = set(), set(), []
    for v, i, j in pairs:
        if i not in used_r and j not in used_d:
            used_r.add(i); used_d.add(j); matches.append((i, j, v))
    tp = len(matches)
    return matches, tp, len(det) - tp, len(ref) - tp


def prf(tp: int, fp: int, fn: int):
    """precision, recall, F1 (defined as 1 when there is nothing to find or report)."""
    p = tp / (tp + fp) if tp + fp > 0 else 1.0
    r = tp / (tp + fn) if tp + fn > 0 else 1.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f1


def signal_power(x, fs, segments) -> float:
    """Mean power of x inside the segments (whole signal if there are none)."""
    if segments:
        parts = [x[int(a * fs): int(b * fs)] for a, b in segments]
        parts = [p for p in parts if len(p)]
        if parts:
            return float(np.mean(np.concatenate(parts) ** 2))
    return float(np.mean(x ** 2))
