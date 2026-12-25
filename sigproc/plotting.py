"""Figures for the call-analysis project (all saved as PNG, headless backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved {path}")


def _ylim(res):
    fs2 = res.feat.f[-1]
    return 0, min(fs2, max(2.0 * res.band[1], res.band[1] + 1000.0))


def plot_overview(audio, res, path, title=""):
    f, t, S = res.feat.f, res.feat.t, res.feat.S
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    ax[0].plot(audio.time, audio.samples, lw=0.4, color="#333")
    ax[0].set_ylabel("Amplitude"); ax[0].set_title(title or "Waveform and detected calls")
    Sdb = 10 * np.log10(S + 1e-20)
    ax[1].pcolormesh(t, f, Sdb, shading="auto", cmap="magma",
                     vmin=np.percentile(Sdb, 5), vmax=np.percentile(Sdb, 99.7))
    ax[1].set_ylim(*_ylim(res)); ax[1].set_ylabel("Frequency (Hz)"); ax[1].set_xlabel("Time (s)")
    ax[1].axhspan(*res.band, color="cyan", alpha=0.07)
    for i, (a, b) in enumerate(res.segments, 1):
        for k in (0, 1):
            ax[k].axvspan(a, b, color="#2ca02c", alpha=0.18)
        ax[1].text(0.5 * (a + b), _ylim(res)[1] * 0.97, str(i), color="white", ha="center",
                   va="top", fontsize=8, fontweight="bold")
    ax[1].grid(False)
    _save(fig, path)


def plot_detection(res, path):
    p = res.params
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(res.feat.t, res.z, lw=0.9, color="#1f77b4", label="detection statistic (z-score)")
    ax.axhline(p.k_high, color="#d62728", ls="--", label=f"high threshold {p.k_high:g}")
    ax.axhline(p.k_low, color="#ff7f0e", ls="--", label=f"low threshold {p.k_low:g}")
    for a, b in res.segments:
        ax.axvspan(a, b, color="#2ca02c", alpha=0.2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("z-score")
    ax.set_title(f"Detection statistic in the {res.band[0]:.0f}-{res.band[1]:.0f} Hz band "
                 f"({res.n_calls} calls)")
    ax.legend(loc="upper right", ncol=3)
    _save(fig, path)


def plot_gallery(res, path, max_calls=20):
    calls = res.calls[:max_calls]
    if not calls:
        return
    cols = min(5, len(calls)); rows = int(np.ceil(len(calls) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.6 * rows), squeeze=False)
    f, t, W = res.feat.f, res.feat.t, 10 * np.log10(res.feat.W + 1e-12)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, c in zip(axs.ravel(), calls):
        ax.axis("on")
        t0, t1 = max(c.start - 0.15, 0), c.end + 0.15
        tm = (t >= t0) & (t <= t1)
        fm = (f >= max(0, c.f_low20 * 0.6)) & (f <= c.f_high20 * 1.5 + 50)
        ax.pcolormesh(t[tm], f[fm], W[np.ix_(fm, tm)], shading="auto", cmap="magma", vmin=0, vmax=25)
        ax.axhline(c.f_peak, color="cyan", lw=0.7, ls="--")
        ax.axvline(c.start, color="lime", lw=0.7); ax.axvline(c.end, color="lime", lw=0.7)
        ax.set_title(f"#{c.index}  {c.duration:.2f} s, {c.f_peak:.0f} Hz\n{c.shape}", fontsize=8)
        ax.grid(False); ax.tick_params(labelsize=7)
    fig.suptitle("Spectrogram of every detected call (dashed: peak frequency)", y=1.0)
    _save(fig, path)


def plot_spectra(res, path):
    if not res.calls:
        return
    f, t, W = res.feat.f, res.feat.t, res.feat.W
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for c in res.calls:
        fr = (t >= c.start) & (t <= c.end)
        Wm = 10 * np.log10(W[:, fr].mean(axis=1) + 1e-12)
        ax[0].plot(f, Wm, lw=0.8, alpha=0.7)
        ax[0].plot(c.f_peak, c.peak_db, "k.", ms=3)
    ax[0].set_xlim(*_ylim(res)); ax[0].set_xlabel("Frequency (Hz)")
    ax[0].set_ylabel("Mean spectrum above noise (dB)"); ax[0].set_title("Spectrum of each call")
    d = [c.duration for c in res.calls]; fp = [c.f_peak for c in res.calls]
    sc = ax[1].scatter(d, fp, c=[c.peak_db for c in res.calls], s=[20 + c.bw10 / 5 for c in res.calls],
                       cmap="viridis", edgecolor="k", linewidth=0.4)
    plt.colorbar(sc, ax=ax[1], label="peak level above noise (dB)")
    ax[1].set_xlabel("Call duration (s)"); ax[1].set_ylabel("Peak frequency (Hz)")
    ax[1].set_title("Duration vs peak frequency (marker size = -10 dB bandwidth)")
    _save(fig, path)


def plot_distributions(df, path):
    if len(df) == 0:
        return
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    for a, (col, lab) in zip(ax.ravel()[:4], [("duration", "Duration (s)"), ("f_peak", "Peak frequency (Hz)"),
                                              ("bw10", "-10 dB bandwidth (Hz)"), ("slope", "Contour slope (Hz/s)")]):
        a.hist(df[col].dropna(), bins=max(5, min(15, len(df))), color="#1f77b4", edgecolor="w")
        a.set_xlabel(lab); a.set_ylabel("calls")
        a.axvline(df[col].median(), color="#d62728", ls="--", label=f"median {df[col].median():.3g}")
        a.legend()
    sh = df["shape"].value_counts()
    ax[1, 1].bar(sh.index, sh.values, color=COLORS[: len(sh)]); ax[1, 1].set_title("Contour shape")
    ax[1, 1].tick_params(axis="x", rotation=20)
    gaps = df["start"].values[1:] - df["end"].values[:-1]
    ax[1, 2].hist(gaps, bins=max(4, min(12, len(gaps))), color="#2ca02c", edgecolor="w")
    ax[1, 2].set_xlabel("Gap between consecutive calls (s)"); ax[1, 2].set_ylabel("count")
    _save(fig, path)


def _panel(ax, sub, sc, metrics=("f1", "precision", "recall")):
    x = sub["level"].values
    for m, col in zip(metrics, COLORS):
        ax.plot(x, sub[m], "o-", ms=3, color=col, label=m)
    ax.fill_between(x, sub["f1"] - sub["f1_ci95"], sub["f1"] + sub["f1_ci95"], color=COLORS[0], alpha=0.2)
    ax.set_ylim(-0.02, 1.05); ax.set_title(sc["title"], fontsize=9); ax.set_xlabel(sc["xlabel"])
    if sc["invert"]:
        ax.invert_xaxis()


def plot_mc_scores(summary, table, path):
    names = list(dict.fromkeys(summary["scenario"]))
    cols = 3; rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.1 * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, n in zip(axs.ravel(), names):
        ax.axis("on"); _panel(ax, summary[summary.scenario == n], table[n])
    axs.ravel()[0].legend(loc="lower left", fontsize=8); axs[0, 0].set_ylabel("score")
    fig.suptitle("Detection quality (mean over Monte-Carlo trials; band = 95 % CI of F1)", y=1.0)
    _save(fig, path)


def plot_mc_counts(summary, table, n_ref, path):
    names = list(dict.fromkeys(summary["scenario"]))
    cols = 3; rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.1 * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, n in zip(axs.ravel(), names):
        ax.axis("on"); sub = summary[summary.scenario == n]; sc = table[n]
        ax.errorbar(sub["level"], sub["n_det"], yerr=sub["n_det_std"].fillna(0), fmt="o-", ms=3,
                    capsize=2, color=COLORS[1], label="detected (mean ± std)")
        ax.axhline(n_ref, color="k", ls="--", label=f"reference ({n_ref})")
        ax.set_title(sc["title"], fontsize=9); ax.set_xlabel(sc["xlabel"])
        if sc["invert"]:
            ax.invert_xaxis()
    axs.ravel()[0].legend(fontsize=8); axs[0, 0].set_ylabel("number of calls")
    fig.suptitle("Call counting under impairments", y=1.0)
    _save(fig, path)


def plot_mc_errors(summary, table, path):
    names = list(dict.fromkeys(summary["scenario"]))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n, col in zip(names, COLORS * 2):
        sub = summary[summary.scenario == n]
        x = np.arange(len(sub))
        ax[0].plot(x, sub["df_peak"], "o-", ms=3, color=col, label=table[n]["title"])
        ax[1].plot(x, sub["dur_err"], "o-", ms=3, color=col)
    ax[0].set_ylabel("mean |peak-frequency error| (Hz)"); ax[1].set_ylabel("mean |duration error| (s)")
    for a in ax:
        a.set_xlabel("severity index (0 = mildest)")
    ax[0].legend(fontsize=7)
    fig.suptitle("Accuracy of the spectral measurements of matched calls", y=1.0)
    _save(fig, path)


def plot_count_box(df, n_ref, path, scenario="combined"):
    sub = df[df.scenario == scenario]
    if sub.empty:
        return
    levels = list(dict.fromkeys(sub["level"]))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot([sub[sub.level == l]["n_det"] for l in levels], tick_labels=[str(l) for l in levels])
    ax.axhline(n_ref, color="k", ls="--", label=f"reference ({n_ref})")
    ax.set_xlabel("severity level"); ax.set_ylabel("detected calls"); ax.legend()
    ax.set_title(f"Distribution of the call count ({scenario})")
    _save(fig, path)


def plot_gridsearch(grid_df, ranked, best, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    sub = grid_df[(grid_df.stat == best.stat) & (grid_df.preproc == best.preproc) &
                  (grid_df.k_low == best.k_low) & (grid_df.min_dur == best.min_dur)]
    pv = sub.pivot_table(index="k_high", columns="win_s", values="f1", aggfunc="mean")
    im = ax[0].imshow(pv.values, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax[0].set_xticks(range(len(pv.columns))); ax[0].set_xticklabels([f"{c:g}" for c in pv.columns])
    ax[0].set_yticks(range(len(pv.index))); ax[0].set_yticklabels([f"{c:g}" for c in pv.index])
    ax[0].set_xlabel("STFT window (s)"); ax[0].set_ylabel("high threshold k_high"); ax[0].grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            ax[0].text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax[0].set_title(f"Mean F1 ({best.stat}, {best.preproc})"); plt.colorbar(im, ax=ax[0])
    tools = ranked.groupby(["stat", "preproc"])["f1"].max().reset_index()
    ax[1].bar([f"{s}\n{p}" for s, p in zip(tools.stat, tools.preproc)], tools.f1, color=COLORS[: len(tools)])
    ax[1].set_ylabel("best mean F1"); ax[1].set_title("Detection tool (statistic / pre-processing)")
    ax[1].set_ylim(0, 1.05)
    for w, g in grid_df.groupby("win_s"):
        pass
    byw = ranked.groupby("win_s")["f1"].max()
    ax[2].plot(byw.index, byw.values, "o-"); ax[2].set_xscale("log")
    ax[2].set_xlabel("STFT window (s)"); ax[2].set_ylabel("best mean F1"); ax[2].set_title("Window length")
    _save(fig, path)


def plot_compare(sum_a, sum_b, table, label_a, label_b, path):
    names = list(dict.fromkeys(sum_a["scenario"]))
    cols = 3; rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.1 * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, n in zip(axs.ravel(), names):
        ax.axis("on"); sc = table[n]
        for s, lab, col, ls in [(sum_a, label_a, "#7f7f7f", "--"), (sum_b, label_b, "#d62728", "-")]:
            sub = s[s.scenario == n]
            ax.plot(sub["level"], sub["f1"], ls, marker="o", ms=3, color=col, label=lab)
        ax.set_ylim(-0.02, 1.05); ax.set_title(sc["title"], fontsize=9); ax.set_xlabel(sc["xlabel"])
        if sc["invert"]:
            ax.invert_xaxis()
    axs.ravel()[0].legend(fontsize=8); axs[0, 0].set_ylabel("F1")
    fig.suptitle("Default vs optimised detector (same impaired signals)", y=1.0)
    _save(fig, path)


def plot_synthetic(rows, errs, path):
    g = rows.groupby("snr")
    snr = g.size().index.values
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    rec = g["recall"].agg(["mean", "std", "size"])
    ax[0].errorbar(snr, rec["mean"], yerr=1.96 * rec["std"].fillna(0) / np.sqrt(rec["size"]), fmt="o-", capsize=2)
    ax[0].set_ylim(0, 1.05); ax[0].set_xlabel("wide-band SNR (dB)"); ax[0].set_ylabel("detection probability")
    ax[0].set_title("Probability of detecting a call"); ax[0].invert_xaxis()
    ax[1].plot(snr, g["fa_per_min"].mean().values, "o-", color="#d62728")
    ax[1].set_xlabel("wide-band SNR (dB)"); ax[1].set_ylabel("false alarms per minute")
    ax[1].set_title("False alarms"); ax[1].invert_xaxis()
    if len(errs):
        e = errs.groupby("snr")
        for col, lab, c in [("d_start", "start frequency", COLORS[0]), ("d_end", "end frequency", COLORS[2])]:
            ax[2].plot(e[col].apply(lambda v: np.sqrt(np.nanmean(v ** 2))).index,
                       e[col].apply(lambda v: np.sqrt(np.nanmean(v ** 2))).values, "o-", color=c, label=lab)
        ax[2].legend(); ax[2].set_xlabel("wide-band SNR (dB)"); ax[2].set_ylabel("RMS error (Hz)")
        ax[2].set_title("Frequency estimation error"); ax[2].invert_xaxis()
        m, s = e["d_dur"].mean(), e["d_dur"].std()
        ax[3].errorbar(m.index, m.values, yerr=s.fillna(0).values, fmt="o-", capsize=2, color=COLORS[3])
        ax[3].axhline(0, color="k", lw=0.6); ax[3].set_xlabel("wide-band SNR (dB)")
        ax[3].set_ylabel("duration error (s), mean ± std"); ax[3].set_title("Duration bias"); ax[3].invert_xaxis()
    _save(fig, path)
