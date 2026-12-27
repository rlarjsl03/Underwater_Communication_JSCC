# JSCC Parameter Recommendation Report

Measured data available: **True**

SNR values in this report are controlled post-channel sweeps; they are not measured link SNR.

## Profiles

### AWGN Baseline

- Backend: `starter_differentiable`
- Measured: `False`
- Reason: Controlled reference required to isolate channel-model effects.

### Synthetic Multipath Fallback

- Backend: `starter_differentiable`
- Measured: `False`
- Reason: Retained only for code validation or when no measured channel is available.

### Measured Nominal Acoustic Channel

- Backend: `official_uwa_replay`
- Measured: `True`
- Reason: Uses the validated measured CIR and paired measured-noise model directly.

### Measured Channel Mismatch

- Backend: `starter_differentiable_approximation`
- Measured: `True`
- Reason: Upper-tail (95th percentile) measured delay dispersion used as a controlled test mismatch.

- Warning: Differentiable starter taps are a PDP approximation quantized to integer symbol intervals; they are not a replacement for official measured replay.
- Warning: The measured p95/median delay scaling collapsed to the nominal profile after integer-symbol quantization; the latest retained tap was moved by one additional symbol to create a resolvable controlled mismatch.

### Measured Nominal (Differentiable Approximation)

- Backend: `starter_differentiable`
- Measured: `True`
- Reason: Enables differentiable training while preserving a compact measured-PDP approximation.

- Warning: Differentiable starter taps are a PDP approximation quantized to integer symbol intervals; they are not a replacement for official measured replay.

## Limitations

- No profile is optimized for PSNR without actual comparable experiment results.
- PDP tap reduction loses diffuse multipath and time variation.
- Measured replay is evaluation-only and non-differentiable.
