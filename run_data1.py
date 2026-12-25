"""
Data 1: vocalisations recorded in the ocean (CallSamples.mp3)

    python run_data1.py                      # full study
    python run_data1.py --quick              # fast preview
    python run_data1.py --band 200 3000      # force the call band (Hz)

Stages
  1. detect and count the calls, measure the spectrum of every call
  2. validate the detector on synthetic calls with exact ground truth
  3. Monte-Carlo study: noise, interference, multipath, reverberation
  4. optimise the detector parameters and tools (grid search)
  5. compare default and optimised detector on identical impaired signals
All figures, tables (CSV) and a Markdown summary are written to results/data1/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sigproc import plotting as pl
from sigproc.audio_io import load_audio
from sigproc.detection import DetectorParams, detect, estimate_band, extract_call
from sigproc.metrics import signal_power
from sigproc.montecarlo import (best_parameters, default_conditions, default_grid,
                                default_scenarios, grid_search, run_mc, scenario_table,
                                summarize, synthetic_validation)


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, lab in [("duration", "duration (s)"), ("f_peak", "peak frequency (Hz)"),
                     ("f_centroid", "centroid frequency (Hz)"), ("bw10", "-10 dB bandwidth (Hz)"),
                     ("f_start", "start frequency (Hz)"), ("f_end", "end frequency (Hz)"),
                     ("slope", "contour slope (Hz/s)"), ("peak_db", "peak level above noise (dB)"),
                     ("n_harm", "number of harmonics")]:
        v = df[col].dropna()
        rows.append(dict(feature=lab, mean=v.mean(), std=v.std(), min=v.min(),
                         median=v.median(), max=v.max()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default="CallSamples.mp3")
    ap.add_argument("--out", default="results/data1")
    ap.add_argument("--trials", type=int, default=30, help="Monte-Carlo trials per condition")
    ap.add_argument("--opt-trials", type=int, default=10, help="trials per condition in the grid search")
    ap.add_argument("--quick", action="store_true", help="few trials, small grid")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resample", type=int, default=None, help="resample to this rate (Hz) before analysis")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--reference", default=None, help="CSV with columns start,end (manual reference calls)")
    ap.add_argument("--win-s", type=float, default=0.04)
    ap.add_argument("--stat", default="mean", choices=["mean", "max", "topk"])
    ap.add_argument("--k-high", type=float, default=6.0)
    ap.add_argument("--k-low", type=float, default=3.0)
    ap.add_argument("--min-dur", type=float, default=0.10)
    ap.add_argument("--max-gap", type=float, default=0.10)
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--skip-opt", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.trials, a.opt_trials = 6, 4
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    md = []

    # ------------------------------------------------------------ 1. analysis of the recording
    print("[1] loading and analysing the recording")
    audio = load_audio(a.audio, fs=a.resample)
    x, fs = audio.samples, audio.fs
    params = DetectorParams(win_s=a.win_s, stat=a.stat, k_high=a.k_high, k_low=a.k_low,
                            min_dur=a.min_dur, max_gap=a.max_gap)
    band = tuple(a.band) if a.band else estimate_band(x, fs, params)
    res = detect(x, fs, params, band=band)
    print(f"    fs = {fs} Hz, duration = {audio.duration:.2f} s, call band = {band[0]:.0f}-{band[1]:.0f} Hz")
    print(f"    detected {res.n_calls} calls")
    calls_df = pd.DataFrame([c.to_dict() for c in res.calls])
    calls_df.to_csv(out / "calls.csv", index=False)
    if a.reference:
        ref = pd.read_csv(a.reference)
        ref_segments = [(float(r.start), float(r.end)) for r in ref.itertuples()]
        ref_calls = [extract_call(res.feat, s, e, band, i + 1) for i, (s, e) in enumerate(ref_segments)]
        print(f"    using {len(ref_segments)} manual reference calls from {a.reference}")
    else:
        ref_segments, ref_calls = list(res.segments), list(res.calls)
    ref_power = signal_power(x, fs, ref_segments)

    pl.plot_overview(audio, res, out / "01_overview.png", f"{Path(a.audio).name}: detected calls")
    pl.plot_detection(res, out / "02_detection_statistic.png")
    pl.plot_gallery(res, out / "03_call_gallery.png")
    pl.plot_spectra(res, out / "04_call_spectra.png")
    pl.plot_distributions(calls_df, out / "05_feature_distributions.png")

    md.append(f"# Data 1: {Path(a.audio).name}\n")
    md.append("## 1. Recording and detector\n")
    md.append(f"* sampling rate {fs} Hz, duration {audio.duration:.2f} s, call band {band[0]:.0f}-{band[1]:.0f} Hz")
    md.append(f"* detector: window {params.win_s} s, statistic `{params.stat}`, thresholds "
              f"{params.k_high:g}/{params.k_low:g} (z-score), min duration {params.min_dur} s, max gap {params.max_gap} s")
    md.append(f"* **number of calls: {res.n_calls}**  (call rate {60 * res.n_calls / audio.duration:.1f} per minute)\n")
    if len(calls_df):
        cols = ["index", "start", "end", "duration", "f_peak", "f_centroid", "bw10", "f_start", "f_end",
                "slope", "shape", "n_harm", "peak_db"]
        md.append("### Calls\n"); md.append(md_table(calls_df[cols], "{:.2f}")); md.append("")
        fs_df = feature_statistics(calls_df)
        fs_df.to_csv(out / "feature_statistics.csv", index=False)
        md.append("### Statistics over the calls\n"); md.append(md_table(fs_df, "{:.2f}"))
        gaps = calls_df["start"].values[1:] - calls_df["end"].values[:-1]
        if len(gaps):
            md.append(f"\nInter-call gap: mean {gaps.mean():.2f} s, std {gaps.std(ddof=1) if len(gaps) > 1 else 0:.2f} s, "
                      f"median {np.median(gaps):.2f} s.")
        md.append("\nContour shapes: " + ", ".join(f"{k} = {v}" for k, v in calls_df["shape"].value_counts().items()) + "\n")
    summary_path = out / "summary.md"

    def flush():
        summary_path.write_text("\n".join(md), encoding="utf-8")
    flush()

    # ------------------------------------------------------------ 2. synthetic validation
    print("[2] validation on synthetic calls with exact truth")
    n_syn = 6 if a.quick else 25
    snr_list = [20, 10, 5, 0, -5, -10, -15]
    rows, errs = synthetic_validation(fs, band, params, snr_list, n_syn, a.seed)
    rows.to_csv(out / "synthetic_trials.csv", index=False)
    pl.plot_synthetic(rows, errs, out / "06_synthetic_validation.png")
    g = rows.groupby("snr", sort=False).agg(detection_prob=("recall", "mean"), precision=("precision", "mean"),
                                              false_alarms_per_min=("fa_per_min", "mean")).reset_index()
    if len(errs):
        e = errs.groupby("snr", sort=False).agg(rms_start_hz=("d_start", lambda v: np.sqrt(np.nanmean(v ** 2))),
                                                 rms_end_hz=("d_end", lambda v: np.sqrt(np.nanmean(v ** 2))),
                                                 dur_bias_s=("d_dur", "mean")).reset_index()
        g = g.merge(e, on="snr", how="left")
    g.to_csv(out / "synthetic_summary.csv", index=False)
    md.append("## 2. Validation on synthetic calls (exact ground truth)\n")
    md.append(f"{n_syn} random scenes of 20 s per SNR, 8 calls each (tonal / up / down sweeps with a harmonic), "
              "white noise, wide-band SNR during the calls.\n")
    md.append(md_table(g, "{:.3f}") + "\n"); flush()

    if a.skip_mc:
        print("    (Monte-Carlo skipped)"); flush(); return

    # ------------------------------------------------------------ 3. Monte Carlo
    print(f"[3] Monte-Carlo robustness study ({a.trials} trials per condition)")
    table = scenario_table(); scenarios = default_scenarios()
    mc = run_mc(x, fs, ref_segments, ref_calls, params, band, ref_power, scenarios, a.trials, a.seed)
    mc.to_csv(out / "mc_default_trials.csv", index=False)
    sm = summarize(mc); sm.to_csv(out / "mc_default_summary.csv", index=False)
    pl.plot_mc_scores(sm, table, out / "07_mc_scores_default.png")
    pl.plot_mc_counts(sm, table, len(ref_segments), out / "08_mc_counts_default.png")
    pl.plot_mc_errors(sm, table, out / "09_mc_measurement_errors.png")
    pl.plot_count_box(mc, len(ref_segments), out / "10_mc_count_boxplot.png")
    md.append(f"## 3. Monte-Carlo study ({a.trials} trials per condition, reference = {len(ref_segments)} calls)\n")
    md.append("Impairments are applied to the recording (noise relative to the mean power inside the calls). "
              "F1 compares detected and reference calls (temporal IoU >= 0.3).\n")
    show = sm[["scenario", "level", "f1", "f1_ci95", "precision", "recall", "n_det", "n_det_std", "p_exact",
               "df_peak", "dur_err"]]
    md.append(md_table(show, "{:.3f}") + "\n"); flush()

    # ------------------------------------------------------------ 4. optimisation
    if a.skip_opt:
        print("    (optimisation skipped)"); flush(); return
    print(f"[4] optimising detector parameters and tools ({a.opt_trials} trials per condition)")
    grid = default_grid(a.quick)
    gdf = grid_search(x, fs, ref_segments, band, ref_power, default_conditions(), a.opt_trials, grid, a.seed)
    best, ranked = best_parameters(gdf, params)
    gdf.to_csv(out / "grid_search_all.csv", index=False)
    ranked.to_csv(out / "grid_search_ranked.csv", index=False)
    pl.plot_gridsearch(gdf, ranked, best, out / "11_optimisation.png")
    base_row = ranked[(ranked.win_s == params.win_s) & (ranked.preproc == params.preproc) &
                      (ranked.stat == params.stat) & (ranked.k_high == params.k_high) &
                      (ranked.k_low == params.k_low) & (ranked.min_dur == params.min_dur)]
    (out / "best_parameters.json").write_text(json.dumps(best.__dict__, indent=2))
    md.append("## 4. Optimisation of the detector parameters and tools\n")
    md.append(f"Grid search over {len(ranked)} parameter sets, averaged over {len(default_conditions())} "
              f"impairment conditions x {a.opt_trials} trials.\n")
    md.append("Best parameter sets (mean F1):\n"); md.append(md_table(ranked.head(10), "{:.3f}") + "\n")
    md.append(f"**Selected:** window {best.win_s} s, statistic `{best.stat}`, pre-processing `{best.preproc}`, "
              f"k_high {best.k_high:g}, k_low {best.k_low:g}, min duration {best.min_dur} s.\n")
    print(f"    best: {best}")

    # ------------------------------------------------------------ 5. comparison
    print("[5] default vs optimised detector on identical impaired signals")
    clean_opt = detect(x, fs, best, band=band)
    mc2 = run_mc(x, fs, ref_segments, ref_calls, best, band, ref_power, scenarios, a.trials, a.seed)
    mc2.to_csv(out / "mc_optimised_trials.csv", index=False)
    sm2 = summarize(mc2); sm2.to_csv(out / "mc_optimised_summary.csv", index=False)
    pl.plot_compare(sm, sm2, table, "default", "optimised", out / "12_default_vs_optimised.png")
    mc["f1_opt"] = mc2["f1"].values
    cmp_rows = []
    for name, grp in mc.groupby("scenario", sort=False):
        d = grp["f1_opt"] - grp["f1"]
        cmp_rows.append(dict(scenario=name, f1_default=grp["f1"].mean(), f1_optimised=grp["f1_opt"].mean(),
                             gain=d.mean(), gain_ci95=1.96 * d.std() / np.sqrt(len(d))))
    cmp_df = pd.DataFrame(cmp_rows); cmp_df.to_csv(out / "comparison.csv", index=False)
    md.append("## 5. Default versus optimised detector\n")
    md.append(f"On the clean recording the optimised detector finds {clean_opt.n_calls} calls "
              f"(default: {res.n_calls}).\n")
    md.append(md_table(cmp_df, "{:.3f}") + "\n"); flush()
    print(f"\nDone in {time.time() - t_start:.0f} s.  Results are in {out}/  (open summary.md)")


if __name__ == "__main__":
    main()
