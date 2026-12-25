# Stochastic Signal Processing

**Final Examination Project | Ocean Vocal Analysis & Speech Enhancement**

A Python-based signal processing project combining time-frequency analysis, automatic detection, noise reduction, parameter optimization and Monte Carlo statistical evaluation.

## 1. Quick Start

Open a Windows PowerShell terminal in the main `Project_2` directory. Python 3.10+ is recommended.

### Install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install PyWavelets soundfile
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry activation.

### Run both experiments

```powershell
python run_data1.py
python run_data2.py --trials 30
```

Results are saved automatically in `results/data1/` and `results/data2/`. Full Monte Carlo experiments may take several minutes or longer, depending on recording length and hardware.

### Quick diagnostic runs (optional)

```powershell
python tune_detector.py CallSamples.mp3
python run_data1.py --skip-mc
python run_data2.py --skip-mc --skip-opt
```

These commands are useful for checking the pipeline before running the full experiments. Diagnostic runs do not generate the complete statistical evaluation.

## 2. Project Overview

| | Data 1 — Ocean vocals (10%) | Data 2 — Personal speech (10%) |
|---|---|---|
| Input | `CallSamples.mp3` | `myown_record.m4a` |
| Analysis | Call detection, duration and spectral features | Voiced/unvoiced classification, pitch, energy and spectral features |
| Methods | STFT, spectral whitening, adaptive background estimation, hysteresis detection | STFT spectral subtraction, discrete wavelet denoising, NLMS adaptive filtering |
| Robustness | Noise, interference, multipath and reverberation | Five synthetic background noise types across six SNR levels |
| Optimization | Detector parameters and preprocessing | Wavelet, STFT and NLMS parameters |
| Evaluation | Detection and measurement performance | SNR improvement, RMSE, correlation and confidence intervals |

## 3. Project Structure

```text
Project_2/
├── CallSamples.mp3          # Ocean vocal recording
├── myown_record.m4a         # Personal speech recording
├── requirements.txt         # Python dependencies
├── inspect_audio.py         # Initial audio inspection
├── tune_detector.py         # Detector diagnostics
├── run_data1.py             # Ocean vocal experiment
├── run_data2.py             # Speech processing experiment
├── sigproc/
│   ├── __init__.py
│   ├── audio_io.py          # Audio loading
│   ├── channel.py           # Noise and channel impairments
│   ├── detection.py         # Call detection
│   ├── metrics.py           # Evaluation metrics
│   ├── montecarlo.py        # Statistical simulation
│   ├── plotting.py          # Scientific visualization
│   ├── spectral.py          # Spectral analysis
│   ├── speech.py            # Speech features and enhancement
│   └── synth.py             # Synthetic validation signals
└── results/
    ├── data1/               # Ocean vocal results
    └── data2/               # Speech results and enhanced audio
```

## 4. Experimental Results

| Output | Data 1 | Data 2 |
|---|---|---|
| Scientific figures | 12 | 13 |
| Monte Carlo design | 1,500 trials per detector | 900 noise realizations at 30 trials per condition |
| Statistical tables | CSV | CSV |
| Selected parameters | `best_parameters.json` | `best_parameters.json` |
| Experiment summary | `summary.md` | `summary.md` |
| Audio examples | — | `audio/*.wav` |

Start with `summary.md` in each results folder. The CSV files contain detailed measurements, and the PNG figures are suitable for inclusion in the examination report.

## 5. Scientific Notes

- Data 1 call counts are automatic estimates; synthetic signals provide known ground truth for validation.
- Data 2 treats the original speech recording as the experimental reference. Speech classification is heuristic, and the background noises are simulated.
- NLMS uses a simulated correlated noise-reference microphone, unlike the single-channel wavelet and STFT methods.
- Monte Carlo results characterize robustness under the tested conditions; they do not establish generalization to all recordings or speakers.

## 6. Reproducibility

Keep both input recordings in the project root and run the scripts from that directory. The virtual environment and Python caches are generated locally and need not be included in the submitted source archive. Preserve the final `results/` folders for report preparation.
