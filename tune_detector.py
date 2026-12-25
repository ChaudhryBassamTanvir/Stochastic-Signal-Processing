"""
Quick diagnostic: how many calls does the detector find for different bands and settings?

    python tune_detector.py CallSamples.mp3
"""
import argparse

import numpy as np

from sigproc.audio_io import load_audio
from sigproc.detection import DetectorParams, detect, estimate_band

ap = argparse.ArgumentParser()
ap.add_argument("audio", nargs="?", default="CallSamples.mp3")
a = ap.parse_args()
x, fs = (lambda au: (au.samples, au.fs))(load_audio(a.audio))
nyq = fs / 2
base = DetectorParams()
auto = tuple(round(v) for v in estimate_band(x, fs, base))
bands = [("auto", auto), ("wide", (50, 0.9 * nyq)), ("low half", (50, 0.5 * nyq)),
         ("100-1000", (100, 1000)), ("100-2000", (100, 2000)), ("200-3000", (200, 3000)),
         ("1000-3500", (1000, min(3500, 0.95 * nyq)))]
print(f"fs = {fs} Hz, duration = {len(x) / fs:.1f} s, auto band = {auto}\n")
print(f"{'band (Hz)':>18} {'stat':>5} | calls at k_high=3 / 4 / 6   | % time marked (k_high=4)")
for name, b in bands:
    if b[0] >= b[1]:
        continue
    for stat in ["mean", "max", "topk"]:
        counts, pct = [], 0.0
        for kh in (3, 4, 6):
            p = base.replace(stat=stat, k_high=kh, k_low=max(1.5, kh / 2))
            r = detect(x, fs, p, band=b, extract=False)
            counts.append(r.n_calls)
            if kh == 4:
                pct = 100 * sum(e - s for s, e in r.segments) / (len(x) / fs)
        print(f"{name + ' ' + str(tuple(int(v) for v in b)):>18} {stat:>5} | "
              f"{counts[0]:>5} {counts[1]:>5} {counts[2]:>5}            | {pct:5.1f} %")