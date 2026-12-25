
"""
Speech analysis and noise reduction for Data 2.

Methods:
    - Frame-based speech classification
    - Fundamental frequency estimation
    - STFT spectral subtraction
    - Discrete wavelet denoising
    - NLMS adaptive noise cancellation
    - Controlled background noise generation
    - Objective performance measurement
"""

from __future__ import annotations

import numpy as np
import pywt

from scipy import signal, ndimage


EPS = 1e-12


# ============================================================
# 1. SPEECH FEATURE EXTRACTION
# ============================================================

def speech_features(x, fs, frame_ms=30, hop_ms=10):

    x = np.asarray(x, dtype=float)

    L = int(fs * frame_ms / 1000)
    H = int(fs * hop_ms / 1000)

    if len(x) < L:
        x = np.pad(x, (0, L - len(x)))

    frames = np.lib.stride_tricks.sliding_window_view(
        x, L
    )[::H]

    t = (np.arange(len(frames)) * H + L / 2) / fs

    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    energy_db = 20 * np.log10(rms + EPS)

    zcr = np.mean(
        frames[:, 1:] * frames[:, :-1] < 0,
        axis=1
    )

    window = np.hanning(L)

    spectrum = np.abs(
        np.fft.rfft(frames * window, axis=1)
    ) ** 2

    frequencies = np.fft.rfftfreq(L, 1 / fs)

    centroid = (
        spectrum @ frequencies
    ) / (spectrum.sum(axis=1) + EPS)

    pitch = np.zeros(len(frames))
    periodicity = np.zeros(len(frames))

    min_lag = max(1, int(fs / 450))
    max_lag = min(L - 2, int(fs / 70))

    for i, frame in enumerate(frames):

        frame = frame - np.mean(frame)

        ac = signal.correlate(
            frame, frame, mode="full", method="fft"
        )[L - 1:]

        ac = ac / (ac[0] + EPS)

        region = ac[min_lag:max_lag + 1]

        if len(region) == 0:
            continue

        peaks, _ = signal.find_peaks(region)

        if len(peaks) == 0:
            continue

        peak = peaks[np.argmax(region[peaks])]

        lag = min_lag + peak

        periodicity[i] = ac[lag]

        if periodicity[i] >= 0.35:
            pitch[i] = fs / lag

    silence_threshold = max(
        np.percentile(energy_db, 95) - 40,
        min(
            np.percentile(energy_db, 15) + 6,
            np.percentile(energy_db, 95) - 15
        )
    )

    active = energy_db > silence_threshold

    voiced = (
        active
        & (periodicity >= 0.35)
        & (zcr < 0.20)
        & (pitch > 0)
    )

    # 0 = silence, 1 = unvoiced, 2 = voiced
    labels = np.zeros(len(frames), dtype=int)

    labels[active] = 1
    labels[voiced] = 2

    labels = ndimage.median_filter(
        labels, size=3, mode="nearest"
    )

    pitch[labels != 2] = 0

    return {
        "time": t,
        "rms": rms,
        "energy_db": energy_db,
        "zcr": zcr,
        "pitch": pitch,
        "periodicity": periodicity,
        "centroid": centroid,
        "labels": labels,
    }


# ============================================================
# 2. BACKGROUND NOISE GENERATION
# ============================================================

def generate_noise(kind, n, fs, rng):

    t = np.arange(n) / fs

    if kind == "white":

        noise = rng.normal(size=n)

    elif kind == "pink":

        frequencies = np.fft.rfftfreq(n, 1 / fs)

        spectrum = np.fft.rfft(
            rng.normal(size=n)
        )

        spectrum /= np.sqrt(
            np.maximum(frequencies, 1)
        )

        noise = np.fft.irfft(spectrum, n=n)

    elif kind == "tonal":

        noise = np.zeros(n)

        for f in [50, 100, 150, 300, 600]:

            noise += np.sin(
                2 * np.pi * f * t
                + rng.uniform(0, 2 * np.pi)
            )

        noise += 0.2 * rng.normal(size=n)

    elif kind == "babble":

        # Synthetic speech-shaped, amplitude-modulated noise.
        # This is not a recording of real competing speakers.

        sos = signal.butter(
            4, [200, 3000],
            btype="bandpass",
            fs=fs,
            output="sos"
        )

        noise = np.zeros(n)

        for _ in range(6):

            carrier = signal.sosfilt(
                sos, rng.normal(size=n)
            )

            envelope = (
                0.5 + 0.5 * np.sin(
                    2 * np.pi * rng.uniform(2, 8) * t
                    + rng.uniform(0, 2 * np.pi)
                )
            )

            noise += envelope * carrier

    elif kind == "impulsive":

        noise = 0.1 * rng.normal(size=n)

        indices = rng.choice(
            n,
            size=max(1, int(0.005 * n)),
            replace=False
        )

        noise[indices] += rng.normal(
            0, 10, len(indices)
        )

    else:

        raise ValueError(f"Unknown noise: {kind}")

    noise -= np.mean(noise)

    return noise / (
        np.sqrt(np.mean(noise ** 2)) + EPS
    )


def mix_noise(clean, noise, snr_db):

    clean_power = np.mean(clean ** 2)

    noise_power = np.mean(noise ** 2)

    target_power = clean_power / (
        10 ** (snr_db / 10)
    )

    scaled_noise = noise * np.sqrt(
        target_power / (noise_power + EPS)
    )

    return clean + scaled_noise, scaled_noise


# ============================================================
# 3. WAVELET DENOISING
# ============================================================

def wavelet_denoise(
    x,
    wavelet="db8",
    level=5,
    threshold_scale=0.8
):

    wave = pywt.Wavelet(wavelet)

    max_level = pywt.dwt_max_level(
        len(x), wave.dec_len
    )

    level = min(level, max_level)

    if level < 1:
        return x.copy()

    coeffs = pywt.wavedec(
        x, wave, level=level
    )

    sigma = np.median(
        np.abs(coeffs[-1])
    ) / 0.6745

    threshold = (
        threshold_scale
        * sigma
        * np.sqrt(2 * np.log(len(x)))
    )

    filtered = [coeffs[0]]

    for detail in coeffs[1:]:

        filtered.append(
            pywt.threshold(
                detail,
                threshold,
                mode="soft"
            )
        )

    reconstructed = pywt.waverec(
        filtered, wave
    )

    return reconstructed[:len(x)]


# ============================================================
# 4. STFT SPECTRAL SUBTRACTION
# ============================================================

def stft_denoise(
    x,
    fs,
    nperseg=512,
    alpha=1.5,
    noise_q=0.15
):

    nperseg = min(nperseg, len(x))

    noverlap = int(0.75 * nperseg)

    f, t, Z = signal.stft(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap
    )

    power = np.abs(Z) ** 2

    frame_power = power.sum(axis=0)

    quiet = frame_power <= np.quantile(
        frame_power, noise_q
    )

    noise_psd = np.mean(
        power[:, quiet], axis=1
    )

    estimated_power = np.maximum(
        power - alpha * noise_psd[:, None],
        0.02 * power
    )

    gain = np.sqrt(
        estimated_power / (power + EPS)
    )

    _, reconstructed = signal.istft(
        Z * gain,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap
    )

    return reconstructed[:len(x)]


# ============================================================
# 5. NLMS ADAPTIVE NOISE CANCELLATION
# ============================================================

def nlms_filter(
    noisy,
    reference,
    order=32,
    mu=0.2
):

    if not 0 < mu < 2:
        raise ValueError("NLMS requires 0 < mu < 2.")

    weights = np.zeros(order)

    padded = np.pad(
        reference, (order - 1, 0)
    )

    output = np.zeros(len(noisy))

    for i in range(len(noisy)):

        u = padded[i:i + order][::-1]

        noise_estimate = np.dot(weights, u)

        error = noisy[i] - noise_estimate

        weights += (
            mu * error * u
            / (np.dot(u, u) + 1e-8)
        )

        output[i] = error

    return output


def simulate_reference(noise, rng):

    # Simulated secondary microphone.
    # It observes correlated background noise,
    # with independent sensor noise.

    reference = noise + (
        0.2 * np.std(noise)
        * rng.normal(size=len(noise))
    )

    return reference


# ============================================================
# 6. OBJECTIVE PERFORMANCE METRICS
# ============================================================

def snr(clean, estimate):

    return 10 * np.log10(
        (np.sum(clean ** 2) + EPS)
        / (
            np.sum((clean - estimate) ** 2)
            + EPS
        )
    )


def performance(clean, noisy, estimate):

    input_snr = snr(clean, noisy)

    output_snr = snr(clean, estimate)

    rmse = np.sqrt(
        np.mean((clean - estimate) ** 2)
    )

    if np.std(estimate) > EPS:
        correlation = np.corrcoef(
            clean, estimate
        )[0, 1]
    else:
        correlation = 0.0

    return {
        "input_snr_db": input_snr,
        "output_snr_db": output_snr,
        "snr_improvement_db": (
            output_snr - input_snr
        ),
        "rmse": rmse,
        "correlation": correlation,
    }
