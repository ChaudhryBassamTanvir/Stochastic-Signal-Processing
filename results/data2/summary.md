# Data 2 - Statistical Speech Processing

## Original recording characteristics

- sampling_rate_hz: 16000
- duration_s: 22.7840
- voiced_percent: 44.0685
- unvoiced_percent: 24.7364
- silence_percent: 31.1951
- mean_pitch_hz: 109.3860
- std_pitch_hz: 43.5749
- rms: 0.0998

## Selected processing parameters

- wavelet: db4
- wavelet_level: 3
- threshold_scale: 1.2
- stft_window: 1024
- stft_alpha: 2.0
- nlms_order: 32
- nlms_mu: 0.05

## Monte Carlo simulation

- Noise types: 5
- SNR levels: 6
- Trials per condition: 30
- Noise realizations: 900

## Mean SNR improvement by method

- NLMS: 3.152 dB
- Noisy: 0.000 dB
- STFT: 4.521 dB
- Wavelet: 1.646 dB

## Experimental limitations

- The original recording is treated as the clean reference, although it may contain existing recording noise.
- Voiced/unvoiced classification is heuristic and has not been manually annotated.
- Babble noise is a synthetic approximation.
- NLMS uses a simulated correlated secondary noise-reference microphone.
- Wavelet and STFT are single-channel methods; NLMS has additional reference information.
- Monte Carlo confidence intervals describe random noise realizations for this recording, not variability across different speakers.