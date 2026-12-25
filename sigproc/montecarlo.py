"""
Monte-Carlo experiments: detector performance under noise, interference,
multipath and reverberation; validation on synthetic scenes with exact truth;
and grid-search optimisation of the detector parameters and tools.

Every trial draws its own random numbers from a generator seeded with
(seed, scenario, level, trial), so results are reproducible and two parameter sets
can be compared on exactly the same impaired signals (paired comparison).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .channel import apply_scenario
from .detection import DetectorParams, detect, hysteresis_segments
from .metrics import match_segments, prf
from .spectral import band_statistic, compute_features, robust_z
from .synth import synth_scene


# ---------------------------------------------------------------- scenarios
def _combined(level):
    i = int(level) - 1
    return dict(noise_snr_db=[20, 12, 6, 0, -6][i], noise_kind="ambient",
                tone_sir_db=[15, 10, 5, 0, -5][i], impulse_sir_db=[15, 10, 5, 0, -5][i],
                multipath=dict(n_paths=4, max_delay=[0.02, 0.05, 0.1, 0.2, 0.3][i]),
                reverb=dict(rt60=[0.1, 0.3, 0.6, 1.0, 1.5][i], drr_db=0.0))


def scenario_table() -> dict:
    """name -> title, x-axis label, severity levels, spec factory, invert axis."""
    snr = [20, 10, 5, 0, -5, -10]
    sir = [10, 5, 0, -5, -10]
    return {
        "white": dict(title="White noise", xlabel="added SNR (dB)", levels=snr, invert=True,
                      make=lambda v: dict(noise_snr_db=v, noise_kind="white")),
        "pink": dict(title="Pink noise (1/f)", xlabel="added SNR (dB)", levels=snr, invert=True,
                     make=lambda v: dict(noise_snr_db=v, noise_kind="pink")),
        "ambient": dict(title="Ocean ambient noise (f^-1.7)", xlabel="added SNR (dB)", levels=snr,
                        invert=True, make=lambda v: dict(noise_snr_db=v, noise_kind="ambient")),
        "tonal": dict(title="Narrow-band interference (ship tones)", xlabel="SIR (dB)", levels=sir,
                      invert=True, make=lambda v: dict(tone_sir_db=v)),
        "impulsive": dict(title="Impulsive interference (snapping shrimp)", xlabel="SIR (dB)",
                          levels=sir, invert=True, make=lambda v: dict(impulse_sir_db=v)),
        "other_calls": dict(title="Interfering callers (FM sweeps)", xlabel="SIR (dB)", levels=sir,
                            invert=True, make=lambda v: dict(chirp_sir_db=v)),
        "multipath": dict(title="Multipath (4 echoes)", xlabel="maximum echo delay (s)",
                          levels=[0.01, 0.03, 0.06, 0.1, 0.2, 0.4], invert=False,
                          make=lambda v: dict(multipath=dict(n_paths=4, max_delay=v))),
        "reverb": dict(title="Reverberation (DRR 0 dB)", xlabel="RT60 (s)",
                       levels=[0.1, 0.25, 0.5, 1.0, 1.5, 2.0], invert=False,
                       make=lambda v: dict(reverb=dict(rt60=v, drr_db=0.0))),
        "combined": dict(title="Combined impairments", xlabel="severity level (1 = mild, 5 = harsh)",
                         levels=[1, 2, 3, 4, 5], invert=False, make=_combined),
    }


def default_scenarios() -> list:
    return list(scenario_table().keys())


# ---------------------------------------------------------------- Monte Carlo on the recording
def run_mc(x, fs, ref_segments, ref_calls, params: DetectorParams, band, ref_power,
           scenarios, n_trials, seed=2026, verbose=True) -> pd.DataFrame:
    table = scenario_table()
    all_names = list(table.keys())
    rows = []
    for name in scenarios:
        sc, sc_i = table[name], all_names.index(name)
        if verbose:
            print(f"    scenario {name:12s} ({len(sc['levels'])} levels x {n_trials} trials)", flush=True)
        for lv_i, lv in enumerate(sc["levels"]):
            spec = sc["make"](lv)
            for tr in range(n_trials):
                rng = np.random.default_rng([seed, sc_i, lv_i, tr])
                y = apply_scenario(x, fs, spec, rng, ref_power, band)
                res = detect(y, fs, params, band=band)
                matches, tp, fp, fn = match_segments(ref_segments, res.segments)
                p, r, f1 = prf(tp, fp, fn)
                df = [abs(res.calls[j].f_peak - ref_calls[i].f_peak) for i, j, _ in matches]
                dd = [abs(res.calls[j].duration - ref_calls[i].duration) for i, j, _ in matches]
                rows.append(dict(scenario=name, level=lv, trial=tr, n_ref=len(ref_segments),
                                 n_det=len(res.segments), tp=tp, fp=fp, fn=fn, precision=p,
                                 recall=r, f1=f1, count_err=len(res.segments) - len(ref_segments),
                                 exact=int(len(res.segments) == len(ref_segments)),
                                 df_peak=np.mean(df) if df else np.nan,
                                 dur_err=np.mean(dd) if dd else np.nan))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, by=("scenario", "level")) -> pd.DataFrame:
    """Mean, standard deviation and 95 % confidence interval per condition."""
    g = df.groupby(list(by), sort=False)
    out = g.agg(n=("f1", "size"), f1=("f1", "mean"), f1_std=("f1", "std"),
                precision=("precision", "mean"), recall=("recall", "mean"),
                n_det=("n_det", "mean"), n_det_std=("n_det", "std"),
                count_err=("count_err", "mean"), p_exact=("exact", "mean"),
                df_peak=("df_peak", "mean"), dur_err=("dur_err", "mean")).reset_index()
    out["f1_ci95"] = 1.96 * out["f1_std"].fillna(0) / np.sqrt(out["n"])
    return out


# ---------------------------------------------------------------- validation with exact truth
def synthetic_validation(fs, band, params, snr_list, n_trials, seed=2026, duration=20.0):
    """Detection probability, false alarms and parameter errors against exact truth."""
    rows, errs = [], []
    for si, snr in enumerate(snr_list):
        for tr in range(n_trials):
            rng = np.random.default_rng([seed, 101, si, tr])
            x, truth = synth_scene(fs, duration, rng, band, snr)
            res = detect(x, fs, params, band=band)
            ref = [(c["t0"], c["t1"]) for c in truth]
            matches, tp, fp, fn = match_segments(ref, res.segments)
            p, r, f1 = prf(tp, fp, fn)
            rows.append(dict(snr=snr, trial=tr, n_truth=len(ref), n_det=len(res.segments), tp=tp,
                             fp=fp, fn=fn, precision=p, recall=r, f1=f1,
                             fa_per_min=fp / (duration / 60)))
            for i, j, _ in matches:
                c, t = res.calls[j], truth[i]
                errs.append(dict(snr=snr, shape=t["shape"],
                                 d_start=c.f_start - t["f_start"], d_end=c.f_end - t["f_end"],
                                 d_dur=c.duration - (t["t1"] - t["t0"]),
                                 d_peak=(c.f_peak - t["f_mean"]) if t["shape"] == "tonal" else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(errs)


# ---------------------------------------------------------------- optimisation
def default_grid(quick=False) -> dict:
    if quick:
        return dict(win_s=[0.02, 0.04, 0.08], preproc=["none", "specsub"], stat=["mean", "max"],
                    k_high=[4, 6, 8], k_low=[2, 3], min_dur=[0.05, 0.15])
    return dict(win_s=[0.01, 0.02, 0.04, 0.08, 0.16], preproc=["none", "specsub"],
                stat=["mean", "max", "topk"], k_high=[4, 5, 6, 8, 10], k_low=[2, 3],
                min_dur=[0.05, 0.15])


def default_conditions() -> list:
    t = scenario_table()
    return [("white 0 dB", t["white"]["make"](0)), ("ambient 5 dB", t["ambient"]["make"](5)),
            ("combined level 3", t["combined"]["make"](3)), ("reverb RT60 1 s", t["reverb"]["make"](1.0))]


def grid_search(x, fs, ref_segments, band, ref_power, conditions, n_trials, grid, seed=2026,
                max_gap=0.10, verbose=True):
    """Exhaustive search of detector parameters and tools; returns every evaluation as a
    DataFrame.  Spectrograms are computed once per (trial, window, pre-processing)."""
    rows = []
    for ci, (cname, spec) in enumerate(conditions):
        if verbose:
            print(f"    condition {cname:18s} ({n_trials} trials)", flush=True)
        for tr in range(n_trials):
            rng = np.random.default_rng([seed, 900, ci, tr])
            y = apply_scenario(x, fs, spec, rng, ref_power, band)
            for win_s, preproc in itertools.product(grid["win_s"], grid["preproc"]):
                feat = compute_features(y, fs, win_s, 0.75, 0.3, preproc)
                for stat in grid["stat"]:
                    z = robust_z(band_statistic(feat.W, feat.f, band, stat))
                    for kh, kl, md in itertools.product(grid["k_high"], grid["k_low"], grid["min_dur"]):
                        if kl >= kh:
                            continue
                        segs = hysteresis_segments(z, feat.t, feat.hop, kh, kl, md, max_gap)
                        _, tp, fp, fn = match_segments(ref_segments, segs)
                        rows.append(dict(cond=cname, trial=tr, win_s=win_s, preproc=preproc, stat=stat,
                                         k_high=kh, k_low=kl, min_dur=md, f1=prf(tp, fp, fn)[2],
                                         abs_count_err=abs(len(segs) - len(ref_segments))))
    return pd.DataFrame(rows)


def best_parameters(grid_df: pd.DataFrame, base: DetectorParams):
    """Parameter set with the highest mean F1 (ties broken by smaller counting error)."""
    keys = ["win_s", "preproc", "stat", "k_high", "k_low", "min_dur"]
    agg = grid_df.groupby(keys).agg(f1=("f1", "mean"), abs_count_err=("abs_count_err", "mean")).reset_index()
    agg = agg.sort_values(["f1", "abs_count_err"], ascending=[False, True]).reset_index(drop=True)
    b = agg.iloc[0]
    best = base.replace(win_s=float(b.win_s), preproc=str(b.preproc), stat=str(b.stat),
                        k_high=float(b.k_high), k_low=float(b.k_low), min_dur=float(b.min_dur))
    return best, agg
