
"""
Data 2: Statistical speech signal processing.

Usage:
    python run_data2.py
    python run_data2.py --skip-mc
    python run_data2.py --trials 30

Outputs:
    results/data2/
"""

from __future__ import annotations

import argparse
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import signal, stats
from scipy.io import wavfile

import pywt

from sigproc.audio_io import load_audio

from sigproc.speech import (
    speech_features,
    generate_noise,
    mix_noise,
    wavelet_denoise,
    stft_denoise,
    nlms_filter,
    simulate_reference,
    performance,
)


NOISE_TYPES = [
    "white",
    "pink",
    "tonal",
    "babble",
    "impulsive",
]

SNR_LEVELS = [-10, -5, 0, 5, 10, 20]

METHODS = [
    "Noisy",
    "Wavelet",
    "STFT",
    "NLMS",
]

COLORS = {
    "Noisy": "#777777",
    "Wavelet": "#2166ac",
    "STFT": "#d6604d",
    "NLMS": "#1b7837",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def savefig(fig, out, filename):

    fig.tight_layout()

    path = out / filename

    fig.savefig(
        path,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"    saved {path}")


def save_audio(path, fs, x):

    wavfile.write(
        path,
        fs,
        np.asarray(x, dtype=np.float32)
    )


def spectrogram_db(x, fs):

    n = min(512, len(x))

    f, t, Z = signal.stft(
        x,
        fs=fs,
        nperseg=n,
        noverlap=int(0.75 * n)
    )

    db = 20 * np.log10(
        np.abs(Z) + 1e-10
    )

    return f, t, db


# ============================================================
# 1. ORIGINAL SPEECH ANALYSIS
# ============================================================

def analyse_speech(x, fs, out):

    features = speech_features(x, fs)

    df = pd.DataFrame(features)

    df["classification"] = df["labels"].map({
        0: "Silence",
        1: "Unvoiced",
        2: "Voiced",
    })

    df.to_csv(
        out / "speech_features.csv",
        index=False
    )

    t = np.arange(len(x)) / fs

    f, ts, S = spectrogram_db(x, fs)

    fig, ax = plt.subplots(
        3, 1,
        figsize=(14, 9),
        sharex=True
    )

    ax[0].plot(
        t, x,
        color="black",
        linewidth=0.6
    )

    ax[0].set_ylabel("Amplitude")
    ax[0].set_title("Original speech recording")

    vmax = np.max(S)

    im = ax[1].pcolormesh(
        ts, f, S,
        shading="auto",
        cmap="magma",
        vmin=vmax - 75,
        vmax=vmax
    )

    ax[1].set_ylim(0, min(5000, fs / 2))
    ax[1].set_ylabel("Frequency (Hz)")
    ax[1].set_title("STFT spectrogram")

    fig.colorbar(
        im, ax=ax[1],
        label="Magnitude (dB)"
    )

    ax[2].step(
        features["time"],
        features["labels"],
        where="mid",
        color="#2166ac"
    )

    ax[2].set_yticks(
        [0, 1, 2],
        ["Silence", "Unvoiced", "Voiced"]
    )

    ax[2].set_xlabel("Time (s)")
    ax[2].set_title("Speech classification")

    savefig(
        fig, out,
        "01_speech_overview.png"
    )

    # Detailed frame-level characteristics.

    fig, ax = plt.subplots(
        4, 1,
        figsize=(14, 10),
        sharex=True
    )

    ft = features["time"]

    ax[0].plot(ft, features["energy_db"])
    ax[0].set_ylabel("Energy (dB)")

    ax[1].plot(ft, features["zcr"])
    ax[1].set_ylabel("Zero-crossing rate")

    voiced = features["pitch"] > 0

    ax[2].scatter(
        ft[voiced],
        features["pitch"][voiced],
        s=5
    )

    ax[2].set_ylabel("Pitch (Hz)")

    ax[3].plot(ft, features["centroid"])
    ax[3].set_ylabel("Centroid (Hz)")
    ax[3].set_xlabel("Time (s)")

    savefig(
        fig, out,
        "02_speech_characteristics.png"
    )

    # Compare voiced and unvoiced spectra.

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    L = int(0.030 * fs)
    H = int(0.010 * fs)

    frames = np.lib.stride_tricks.sliding_window_view(
        x, L
    )[::H]

    frequencies = np.fft.rfftfreq(
        L, 1 / fs
    )

    for label, name, color in [
        (1, "Unvoiced", "#d6604d"),
        (2, "Voiced", "#2166ac"),
    ]:

        selected = frames[
            features["labels"] == label
        ]

        if len(selected) == 0:
            continue

        P = np.mean(
            np.abs(
                np.fft.rfft(
                    selected * np.hanning(L),
                    axis=1
                )
            ) ** 2,
            axis=0
        )

        ax.plot(
            frequencies,
            10 * np.log10(P + 1e-12),
            label=name,
            color=color
        )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Average spectral power (dB)")
    ax.set_title("Voiced versus unvoiced spectra")
    ax.legend()

    savefig(
        fig, out,
        "03_voiced_unvoiced_spectra.png"
    )

    # Feature distributions.

    fig, ax = plt.subplots(
        1, 3,
        figsize=(15, 4)
    )

    for i, (key, title) in enumerate([
        ("energy_db", "Energy (dB)"),
        ("zcr", "Zero-crossing rate"),
        ("centroid", "Spectral centroid (Hz)"),
    ]):

        for label, name in [
            (1, "Unvoiced"),
            (2, "Voiced")
        ]:

            values = features[key][
                features["labels"] == label
            ]

            if len(values):

                ax[i].hist(
                    values,
                    bins=30,
                    alpha=0.6,
                    density=True,
                    label=name
                )

        ax[i].set_xlabel(title)
        ax[i].set_ylabel("Density")
        ax[i].legend()

    savefig(
        fig, out,
        "04_feature_distributions.png"
    )

    summary = {
        "sampling_rate_hz": int(fs),
        "duration_s": float(len(x) / fs),
        "voiced_percent": float(
            100 * np.mean(features["labels"] == 2)
        ),
        "unvoiced_percent": float(
            100 * np.mean(features["labels"] == 1)
        ),
        "silence_percent": float(
            100 * np.mean(features["labels"] == 0)
        ),
        "mean_pitch_hz": (
            float(np.mean(features["pitch"][voiced]))
            if np.any(voiced) else None
        ),
        "std_pitch_hz": (
            float(np.std(features["pitch"][voiced]))
            if np.any(voiced) else None
        ),
        "rms": float(
            np.sqrt(np.mean(x ** 2))
        ),
    }

    return summary


# ============================================================
# 2. WAVELET DECOMPOSITION
# ============================================================

def plot_wavelet(x, fs, out):

    wavelet = "db8"

    level = min(
        5,
        pywt.dwt_max_level(
            len(x),
            pywt.Wavelet(wavelet).dec_len
        )
    )

    coeffs = pywt.wavedec(
        x, wavelet, level=level
    )

    fig, ax = plt.subplots(
        len(coeffs), 1,
        figsize=(13, 2 * len(coeffs)),
        squeeze=False
    )

    for i, c in enumerate(coeffs):

        name = (
            f"Approximation A{level}"
            if i == 0
            else f"Detail D{level - i + 1}"
        )

        tc = np.linspace(
            0, len(x) / fs,
            len(c),
            endpoint=False
        )

        ax[i, 0].plot(
            tc, c,
            linewidth=0.6
        )

        ax[i, 0].set_ylabel(name)

    ax[-1, 0].set_xlabel("Approximate time (s)")

    fig.suptitle(
        "Multiresolution wavelet decomposition"
    )

    savefig(
        fig, out,
        "05_wavelet_decomposition.png"
    )


# ============================================================
# 3. DENOISING METHODS
# ============================================================

def process_methods(noisy, reference, fs, params):

    return {
        "Noisy": noisy,

        "Wavelet": wavelet_denoise(
            noisy,
            wavelet=params["wavelet"],
            level=params["wavelet_level"],
            threshold_scale=params["threshold_scale"]
        ),

        "STFT": stft_denoise(
            noisy,
            fs,
            nperseg=params["stft_window"],
            alpha=params["stft_alpha"]
        ),

        "NLMS": nlms_filter(
            noisy,
            reference,
            order=params["nlms_order"],
            mu=params["nlms_mu"]
        ),
    }


# ============================================================
# 4. PARAMETER OPTIMIZATION
# ============================================================

def optimise(clean, fs, out, seed):

    rng = np.random.default_rng(seed)

    # Limit the optimization signal to six seconds.
    # The later robustness evaluation uses different
    # noise realizations and the full recording.

    n = min(len(clean), 6 * fs)

    start = int(
        np.argmax(
            np.convolve(
                clean ** 2,
                np.ones(min(fs, len(clean))) /
                min(fs, len(clean)),
                mode="same"
            )
        )
    ) if len(clean) < 2000 else int(
        np.argmax(
            signal.fftconvolve(
                clean ** 2,
                np.ones(min(fs, len(clean))),
                mode="same"
            )
        )
    )

    start = max(
        0,
        min(start - n // 2, len(clean) - n)
    )

    target = clean[start:start + n]

    conditions = []

    for kind in ["white", "pink", "babble"]:

        for level in [0, 5]:

            for _ in range(3):

                noise = generate_noise(
                    kind, len(target), fs, rng
                )

                noisy, actual_noise = mix_noise(
                    target, noise, level
                )

                ref = simulate_reference(
                    actual_noise, rng
                )

                conditions.append(
                    (noisy, ref)
                )

    rows = []

    candidates = []

    for wave in ["db4", "db8", "sym8"]:

        for level in [3, 5]:

            for scale in [0.4, 0.8, 1.2]:

                candidates.append((
                    "Wavelet",
                    {
                        "wavelet": wave,
                        "wavelet_level": level,
                        "threshold_scale": scale,
                    }
                ))

    for window in [256, 512, 1024]:

        for alpha in [1.0, 1.5, 2.0]:

            candidates.append((
                "STFT",
                {
                    "stft_window": window,
                    "stft_alpha": alpha,
                }
            ))

    for order in [8, 16, 32]:

        for mu in [0.05, 0.2, 0.5]:

            candidates.append((
                "NLMS",
                {
                    "nlms_order": order,
                    "nlms_mu": mu,
                }
            ))

    for method, p in candidates:

        scores = []

        for noisy, ref in conditions:

            if method == "Wavelet":

                estimate = wavelet_denoise(
                    noisy,
                    p["wavelet"],
                    p["wavelet_level"],
                    p["threshold_scale"]
                )

            elif method == "STFT":

                estimate = stft_denoise(
                    noisy,
                    fs,
                    p["stft_window"],
                    p["stft_alpha"]
                )

            else:

                estimate = nlms_filter(
                    noisy,
                    ref,
                    p["nlms_order"],
                    p["nlms_mu"]
                )

            scores.append(
                performance(
                    target, noisy, estimate
                )["snr_improvement_db"]
            )

        rows.append({
            "method": method,
            "parameters": json.dumps(p),
            "mean_improvement_db": np.mean(scores),
            "std_improvement_db": np.std(
                scores, ddof=1
            ),
        })

    df = pd.DataFrame(rows)

    df = df.sort_values(
        "mean_improvement_db",
        ascending=False
    )

    df.to_csv(
        out / "parameter_optimisation.csv",
        index=False
    )

    best = {}

    fig, ax = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    for i, method in enumerate(METHODS[1:]):

        subset = df[
            df["method"] == method
        ].reset_index(drop=True)

        best.update(
            json.loads(
                subset.iloc[0]["parameters"]
            )
        )

        ax[i].bar(
            np.arange(len(subset)),
            subset["mean_improvement_db"],
            color=COLORS[method]
        )

        ax[i].set_title(method)
        ax[i].set_xlabel("Ranked configuration")
        ax[i].set_ylabel("Mean SNR improvement (dB)")

    savefig(
        fig, out,
        "06_parameter_optimisation.png"
    )

    return best


# ============================================================
# 5. EXAMPLE NOISE REDUCTION
# ============================================================

def demonstration(clean, fs, out, params, seed):

    rng = np.random.default_rng(seed)

    noise = generate_noise(
        "pink", len(clean), fs, rng
    )

    noisy, actual_noise = mix_noise(
        clean, noise, 0
    )

    reference = simulate_reference(
        actual_noise, rng
    )

    outputs = process_methods(
        noisy, reference, fs, params
    )

    all_signals = {
        "Clean reference": clean,
        **outputs
    }

    t = np.arange(len(clean)) / fs

    fig, ax = plt.subplots(
        5, 1,
        figsize=(14, 10),
        sharex=True
    )

    rows = []

    audio_dir = out / "audio"

    audio_dir.mkdir(exist_ok=True)

    for i, (name, x) in enumerate(
        all_signals.items()
    ):

        ax[i].plot(
            t, x,
            linewidth=0.5
        )

        ax[i].set_ylabel(name)

        filename = name.lower().replace(" ", "_")

        save_audio(
            audio_dir / f"{filename}.wav",
            fs, x
        )

        if name != "Clean reference":

            rows.append({
                "method": name,
                **performance(clean, noisy, x)
            })

    ax[-1].set_xlabel("Time (s)")

    savefig(
        fig, out,
        "07_denoising_waveforms.png"
    )

    # All spectrograms use the same magnitude scale.

    spectra = {
        name: spectrogram_db(x, fs)
        for name, x in all_signals.items()
    }

    vmax = max(
        np.max(S)
        for f, t, S in spectra.values()
    )

    fig, ax = plt.subplots(
        5, 1,
        figsize=(14, 13),
        sharex=True
    )

    for i, (name, (f, t, S)) in enumerate(
        spectra.items()
    ):

        im = ax[i].pcolormesh(
            t, f, S,
            shading="auto",
            cmap="magma",
            vmin=vmax - 75,
            vmax=vmax
        )

        ax[i].set_title(name)
        ax[i].set_ylabel("Hz")
        ax[i].set_ylim(0, min(5000, fs / 2))

        fig.colorbar(
            im, ax=ax[i],
            label="dB"
        )

    ax[-1].set_xlabel("Time (s)")

    savefig(
        fig, out,
        "08_denoising_spectrograms.png"
    )

    pd.DataFrame(rows).to_csv(
        out / "example_comparison.csv",
        index=False
    )


# ============================================================
# 6. MONTE CARLO SIMULATION
# ============================================================

def monte_carlo(
    clean, fs, out,
    params, trials, seed
):

    rng = np.random.default_rng(seed)

    rows = []

    for kind in NOISE_TYPES:

        for level in SNR_LEVELS:

            print(
                f"    {kind:10s} "
                f"SNR = {level:3d} dB "
                f"({trials} trials)",
                flush=True
            )

            for trial in range(trials):

                noise = generate_noise(
                    kind, len(clean), fs, rng
                )

                noisy, actual_noise = mix_noise(
                    clean, noise, level
                )

                reference = simulate_reference(
                    actual_noise, rng
                )

                outputs = process_methods(
                    noisy, reference, fs, params
                )

                for method, estimate in outputs.items():

                    rows.append({
                        "noise": kind,
                        "target_snr_db": level,
                        "trial": trial + 1,
                        "method": method,
                        **performance(
                            clean, noisy, estimate
                        )
                    })

    df = pd.DataFrame(rows)

    df.to_csv(
        out / "mc_trials.csv",
        index=False
    )

    group = [
        "noise",
        "target_snr_db",
        "method"
    ]

    summary = df.groupby(group).agg(
        mean_output_snr_db=(
            "output_snr_db", "mean"
        ),
        std_output_snr_db=(
            "output_snr_db", "std"
        ),
        mean_improvement_db=(
            "snr_improvement_db", "mean"
        ),
        std_improvement_db=(
            "snr_improvement_db", "std"
        ),
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_correlation=(
            "correlation", "mean"
        ),
        n=("trial", "count"),
    ).reset_index()

    summary["ci95_db"] = (
        stats.t.ppf(
            0.975,
            summary["n"] - 1
        )
        * summary["std_improvement_db"]
        / np.sqrt(summary["n"])
    )

    summary.to_csv(
        out / "mc_summary.csv",
        index=False
    )

    return df, summary


# ============================================================
# 7. STATISTICAL VISUALIZATION
# ============================================================

def plot_statistics(df, summary, out):

    fig, ax = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    ax = ax.ravel()

    for i, kind in enumerate(NOISE_TYPES):

        for method in METHODS:

            d = summary[
                (summary["noise"] == kind)
                & (summary["method"] == method)
            ].sort_values("target_snr_db")

            ax[i].errorbar(
                d["target_snr_db"],
                d["mean_improvement_db"],
                yerr=d["ci95_db"],
                marker="o",
                capsize=3,
                label=method,
                color=COLORS[method]
            )

        ax[i].axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=0.8
        )

        ax[i].set_title(kind.capitalize())
        ax[i].set_xlabel("Input SNR (dB)")
        ax[i].set_ylabel("SNR improvement (dB)")
        ax[i].legend()

    ax[-1].axis("off")

    savefig(
        fig, out,
        "09_mc_snr_improvement.png"
    )

    fig, ax = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    ax = ax.ravel()

    for i, kind in enumerate(NOISE_TYPES):

        for method in METHODS:

            d = summary[
                (summary["noise"] == kind)
                & (summary["method"] == method)
            ].sort_values("target_snr_db")

            ax[i].plot(
                d["target_snr_db"],
                d["mean_rmse"],
                marker="o",
                label=method,
                color=COLORS[method]
            )

        ax[i].set_title(kind.capitalize())
        ax[i].set_xlabel("Input SNR (dB)")
        ax[i].set_ylabel("Mean RMSE")
        ax[i].legend()

    ax[-1].axis("off")

    savefig(
        fig, out,
        "10_mc_rmse.png"
    )

    fig, ax = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    ax = ax.ravel()

    for i, kind in enumerate(NOISE_TYPES):

        for method in METHODS:

            d = summary[
                (summary["noise"] == kind)
                & (summary["method"] == method)
            ].sort_values("target_snr_db")

            ax[i].plot(
                d["target_snr_db"],
                d["mean_correlation"],
                marker="o",
                label=method,
                color=COLORS[method]
            )

        ax[i].set_title(kind.capitalize())
        ax[i].set_xlabel("Input SNR (dB)")
        ax[i].set_ylabel("Mean correlation")
        ax[i].legend()

    ax[-1].axis("off")

    savefig(
        fig, out,
        "11_mc_correlation.png"
    )

    fig, ax = plt.subplots(
        1, 5,
        figsize=(18, 5),
        sharey=True
    )

    for i, kind in enumerate(NOISE_TYPES):

        d = df[
            (df["noise"] == kind)
            & (df["target_snr_db"] == 0)
        ]

        values = [
            d[d["method"] == m][
                "snr_improvement_db"
            ].values
            for m in METHODS
        ]

        ax[i].boxplot(values)

        ax[i].set_xticks(
            range(1, len(METHODS) + 1),
            METHODS,
            rotation=35
        )

        ax[i].set_title(kind.capitalize())

    ax[0].set_ylabel("SNR improvement (dB)")

    fig.suptitle(
        "Monte Carlo distributions at 0 dB input SNR"
    )

    savefig(
        fig, out,
        "12_mc_boxplots.png"
    )

    pivot = summary.groupby([
        "noise", "method"
    ])["mean_improvement_db"].mean().unstack()

    pivot = pivot.reindex(
        index=NOISE_TYPES,
        columns=METHODS
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    im = ax.imshow(
        pivot.values,
        cmap="RdYlGn",
        aspect="auto"
    )

    ax.set_xticks(
        range(len(METHODS)),
        METHODS
    )

    ax.set_yticks(
        range(len(NOISE_TYPES)),
        NOISE_TYPES
    )

    for i in range(len(NOISE_TYPES)):

        for j in range(len(METHODS)):

            ax.text(
                j, i,
                f"{pivot.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        im, ax=ax,
        label="Mean SNR improvement (dB)"
    )

    ax.set_title(
        "Overall noise reduction performance"
    )

    savefig(
        fig, out,
        "13_performance_heatmap.png"
    )

    pivot.to_csv(
        out / "overall_comparison.csv"
    )


# ============================================================
# 8. AUTOMATIC SUMMARY REPORT
# ============================================================

def write_summary(
    out, speech_summary,
    params, trials,
    mc_summary=None
):

    lines = [
        "# Data 2 - Statistical Speech Processing",
        "",
        "## Original recording characteristics",
        "",
    ]

    for key, value in speech_summary.items():

        if isinstance(value, float):
            value = f"{value:.4f}"

        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Selected processing parameters",
        "",
    ])

    for key, value in params.items():

        lines.append(f"- {key}: {value}")

    if mc_summary is not None:

        lines.extend([
            "",
            "## Monte Carlo simulation",
            "",
            f"- Noise types: {len(NOISE_TYPES)}",
            f"- SNR levels: {len(SNR_LEVELS)}",
            f"- Trials per condition: {trials}",
            f"- Noise realizations: "
            f"{len(NOISE_TYPES) * len(SNR_LEVELS) * trials}",
            "",
            "## Mean SNR improvement by method",
            "",
        ])

        overall = mc_summary.groupby(
            "method"
        )["mean_improvement_db"].mean()

        for method, score in overall.items():

            lines.append(
                f"- {method}: {score:.3f} dB"
            )

    lines.extend([
        "",
        "## Experimental limitations",
        "",
        "- The original recording is treated as "
        "the clean reference, although it may "
        "contain existing recording noise.",
        "- Voiced/unvoiced classification is "
        "heuristic and has not been manually annotated.",
        "- Babble noise is a synthetic approximation.",
        "- NLMS uses a simulated correlated "
        "secondary noise-reference microphone.",
        "- Wavelet and STFT are single-channel "
        "methods; NLMS has additional reference information.",
        "- Monte Carlo confidence intervals describe "
        "random noise realizations for this recording, "
        "not variability across different speakers.",
    ])

    (out / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        default="myown_record.m4a"
    )

    parser.add_argument(
        "--fs",
        type=int,
        default=16000
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    parser.add_argument(
        "--skip-mc",
        action="store_true"
    )

    parser.add_argument(
        "--skip-opt",
        action="store_true"
    )

    args = parser.parse_args()

    if args.fs < 8000:
        parser.error("--fs must be at least 8000 Hz.")

    if args.trials < 2:
        parser.error("--trials must be at least 2.")

    start_time = time.perf_counter()

    out = Path("results/data2")

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    print("[1] Loading and analysing speech")

    audio = load_audio(
        args.audio,
        fs=args.fs
    )

    x = np.asarray(
        audio.samples,
        dtype=float
    )

    fs = audio.fs

    x -= np.mean(x)

    if len(x) < int(0.03 * fs):
        raise ValueError("Recording is too short.")

    if np.max(np.abs(x)) < 1e-10:
        raise ValueError("Recording contains no signal.")

    x /= np.max(np.abs(x))

    print(f"    fs = {fs} Hz")
    print(f"    duration = {len(x) / fs:.2f} s")

    speech_summary = analyse_speech(
        x, fs, out
    )

    print(
        f"    voiced = "
        f"{speech_summary['voiced_percent']:.1f}%"
    )

    print(
        f"    unvoiced = "
        f"{speech_summary['unvoiced_percent']:.1f}%"
    )

    print(
        f"    silence = "
        f"{speech_summary['silence_percent']:.1f}%"
    )

    print("[2] Wavelet decomposition")

    plot_wavelet(x, fs, out)

    params = {
        "wavelet": "db8",
        "wavelet_level": 5,
        "threshold_scale": 0.8,
        "stft_window": 512,
        "stft_alpha": 1.5,
        "nlms_order": 32,
        "nlms_mu": 0.2,
    }

    print("[3] Parameter optimization")

    if not args.skip_opt:

        params = optimise(
            x, fs, out,
            args.seed
        )

    else:

        print("    Optimization skipped")

    (out / "best_parameters.json").write_text(
        json.dumps(params, indent=4),
        encoding="utf-8"
    )

    print(
        json.dumps(params, indent=4)
    )

    print("[4] Noise reduction demonstration")

    demonstration(
        x, fs, out,
        params,
        args.seed + 1
    )

    mc_summary = None

    if not args.skip_mc:

        print("[5] Monte Carlo robustness study")

        df, mc_summary = monte_carlo(
            x, fs, out,
            params,
            args.trials,
            args.seed + 2
        )

        print("[6] Statistical visualization")

        plot_statistics(
            df, mc_summary, out
        )

    else:

        print("    Monte Carlo skipped")

    print("[7] Writing summary report")

    write_summary(
        out,
        speech_summary,
        params,
        args.trials,
        mc_summary
    )

    (out / "speech_summary.json").write_text(
        json.dumps(
            speech_summary,
            indent=4
        ),
        encoding="utf-8"
    )

    elapsed = time.perf_counter() - start_time

    print(f"\nDone in {elapsed:.1f} s.")
    print(f"Results are in {out}")


if __name__ == "__main__":
    main()
