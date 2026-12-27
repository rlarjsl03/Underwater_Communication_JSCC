"""Analyze the official drift-restored CIR and build disjoint surrogate banks."""

from __future__ import annotations

import inspect
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.cir_metrics import (NoiseFloorPolicy, calculate_delay_metrics,
                                 coherence_bandwidth_from_pdp, distribution_summary,
                                 representative_taps)
from analysis.doppler import doppler_spectrum, temporal_correlation
from analysis.noise import analyze_noise_model
from data_adapters.subpipe_segmentation import json_file, write_csv
from data_adapters.uwa_channels import (file_digest, inspect_channel, inspect_noise,
                                       official_unpack, open_channel)


BLACK_METADATA = {"bandwidth_hz": 12500., "site": "Mariana Trench", "date": "2024-10",
                  "tx_depth_m": 8718., "rx_depth_m": 6., "water_depth_m": 8720.,
                  "range_m_approximate": 8700., "mobility": "moored", "receiver_array": "planar, 8 elements",
                  "source": "https://uwa-channels.github.io/channels/black/", "provenance": "DATASET_METADATA"}


def partition_recording(count, fs_time, guard_s=1.0):
    if count < 1 or fs_time <= 0 or guard_s < 0:
        raise ValueError("invalid record length, time sample rate, or gap")
    edges = [0, round(.50 * count), round(.65 * count), round(.80 * count), count]
    half = int(np.ceil(guard_s * fs_time / 2))
    result = {}
    for index, split in enumerate(("train", "val", "matched", "test")):
        start = edges[index] + (half if index > 0 else 0)
        end = edges[index + 1] - (half if index < 3 else 0)
        if end - start < 8:
            return {}
        result[split] = (start, end)
    return result


def time_metrics(h, sample_rate):
    if (h.ndim != 3 or min(h.shape[1:]) <= 0 or not np.iscomplexobj(h)
            or not np.isfinite(sample_rate) or sample_rate <= 0):
        raise ValueError("time metrics require complex [snapshots, receivers, delay] and a positive rate")
    n = h.shape[0]
    if n < 8 or not np.any(h[:, 0]):
        result = {"status": "NOT_AVAILABLE", "snapshot_count": n, "nyquist_hz": sample_rate / 2,
                  "reason": "Fewer than eight time samples or zero channel energy"}
        return result, None, None
    power = np.mean(np.abs(h[:, 0]) ** 2, axis=0)
    strongest = np.argsort(power)[-min(3, int(np.count_nonzero(power))):]
    series = h[:, 0, strongest]
    temporal = temporal_correlation(series, sample_rate, maximum_lag_seconds=(n - 1) / (2 * sample_rate))
    spectrum = doppler_spectrum(series, sample_rate)
    block_size = max(8, int(round(2 * sample_rate)))
    spreads = [doppler_spectrum(block, sample_rate)["spread_rms_hz"]
               for start in range(0, n - block_size + 1, block_size)
               if np.any(block := series[start:start + block_size])]
    result = {key: value for key, value in spectrum.items() if key not in {"frequency_hz", "psd"}}
    result.update(status="AVAILABLE", coherence_time_s=temporal["coherence_time_s"],
                  coherence_threshold=temporal["threshold"], coherence_censored=temporal["censored"],
                  coherence_lower_bound_s=temporal["lower_bound_s"],
                  doppler_rms_hz_2s_blocks=distribution_summary(np.asarray(spreads)),
                  observation_s=n / sample_rate, strong_delay_indices=strongest.tolist(),
                  temporal_definition=temporal["definition"],
                  doppler_definition=("Welch spectrum on the three strongest bins of unpacked h; "
                                      "includes resolved common phase/drift and tap fluctuation"))
    return result, spectrum, temporal


def quantize_taps(h, fs_delay, symbol_rate, policy=None):
    """Round native-bin delays, retain corrected energy, and carry bin phase trajectories."""
    metrics = calculate_delay_metrics(h, fs_delay, policy)
    if not np.any(metrics.valid) or symbol_rate <= 0:
        raise ValueError("valid nonzero CIR snapshots and positive symbol rate are needed")
    powers = np.abs(h[:, 0]) ** 2
    corrected = np.where(powers >= metrics.threshold_power[:, 0, None],
                         np.maximum(powers - metrics.noise_floor_power[:, 0, None], 0.), 0.)
    native_delay = np.arange(h.shape[-1]) / fs_delay
    bins = np.rint(native_delay * symbol_rate).astype(int)
    gains, delays = [], []
    for delay in np.unique(bins):
        indices = np.flatnonzero(bins == delay)
        energy = corrected[:, indices]
        energy_sum = energy.sum(axis=1)
        if not np.any(energy_sum):
            continue
        representative = indices[np.argmax(energy, axis=1)]
        phases = np.angle(h[np.arange(len(h)), 0, representative])
        gains.append(np.sqrt(energy_sum) * np.exp(1j * phases))
        delays.append(int(delay))
    amplitudes = np.stack(gains, axis=1)
    mean_energy = np.mean(np.abs(amplitudes) ** 2, axis=0)
    # Keep all bins within -30 dB mean energy of the strongest retained bin.
    retain = mean_energy >= mean_energy.max() * 1e-3
    selected_delays = np.asarray(delays)[retain]
    selected = amplitudes[:, retain]
    retained_energy = float(mean_energy[retain].sum() / mean_energy.sum())
    relative_delays = selected_delays - selected_delays.min()
    normalized = selected / np.sqrt(mean_energy[retain].sum())
    p = mean_energy[retain] / mean_energy[retain].sum()
    tau = relative_delays / symbol_rate
    rms = float(np.sqrt(np.sum(p * (tau - (p @ tau)) ** 2)))
    centers = np.arange(1, len(normalized) - 1, 2)
    observed = normalized[centers]
    interp_relative_rms = None
    if observed.size and np.any(observed):
        interpolated = .5 * (normalized[centers - 1] + normalized[centers + 1])
        interp_relative_rms = float(np.sqrt(np.sum(np.abs(observed - interpolated) ** 2)
                                           / np.sum(np.abs(observed) ** 2)))
    diagnostics = {"delays_symbols": relative_delays.tolist(),
                   "relative_delay_s": tau.tolist(),
                   "normalized_mean_tap_power": p.tolist(),
                   "source_first_symbol_bin": int(selected_delays.min()),
                   "max_single_bin_rounding_error_s": float(np.max(np.abs(bins / symbol_rate - native_delay))),
                   "retained_corrected_energy_fraction": retained_energy, "pdp_rms_delay_s": rms,
                   "alternate_snapshot_interpolation_relative_rms": interp_relative_rms,
                   "time_error_diagnostic": "Reconstruct omitted odd snapshots from adjacent even snapshots. "
                                            "Tests native sample interpolation, not unknown inter-snapshot truth.",
                   "source_snapshot_count": h.shape[0],
                   "provenance": "DERIVED",
                   "method": "Rounded delay bins with summed noise-corrected power and strongest native phase"}
    return np.asarray(normalized, dtype=np.complex64), relative_delays, diagnostics


def _delay(h, fs_delay, fs_time, band, policy):
    metrics = calculate_delay_metrics(h, fs_delay, policy)
    mean_excess = metrics.mean_excess_delay_s - metrics.first_significant_delay_s
    frequency = None
    if band and metrics.pdp.sum() > 0 and metrics.pdp.size > 1:
        frequency = coherence_bandwidth_from_pdp(metrics.pdp, fs_delay, max_separation_hz=band)
    result = {"valid_fraction": float(metrics.valid.mean()),
              "mean_excess_delay_s": distribution_summary(mean_excess, fs_time_hz=fs_time),
              "rms_delay_spread_s": distribution_summary(metrics.rms_delay_spread_s, fs_time_hz=fs_time),
              "maximum_significant_excess_delay_s": distribution_summary(
                  metrics.maximum_significant_delay_s, fs_time_hz=fs_time),
              "pdp_peak_taps": representative_taps(h, fs_delay),
              "coherence_bandwidth": {key: val for key, val in frequency.items()
                                      if key not in {"frequency_separation_hz", "correlation_magnitude"}}
              if frequency else None}
    return result, metrics, frequency


def _plot(out, filename, x, y, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    ax.plot(x, y, color="#116677", linewidth=1.5)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=.23)
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-14) / max(np.max(power), 1e-14))


def _artifacts(out, h, info, metrics, temporal, spectrum, noise, freq_response, splits):
    if not np.any(metrics.valid):
        return
    title = f"{info['codename']} · receiver {info['selected_receiver']} · official unpack"
    _plot(out, "pdp.png", metrics.delay_s * 1000, _db(metrics.pdp), "Delay (ms)", "Relative PDP (dB)", title)
    fs_time = info["fs_time_hz"]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    ax.plot(np.arange(h.shape[0]) / fs_time, metrics.rms_delay_spread_s[:, 0] * 1000, linewidth=.8)
    for name, details in splits.items():
        ax.axvspan(*details["interval_s"], alpha=.1, label=name)
    if splits:
        ax.legend(ncol=4)
    ax.set(xlabel="Record time (s)", ylabel="RMS delay spread (ms)", title=title)
    fig.savefig(out / "delay_spread.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    mesh = ax.imshow(_db(np.abs(h[:, 0, :])**2).T, origin="lower", aspect="auto",
                     extent=(0, h.shape[0] / fs_time, 0, metrics.delay_s[-1] * 1000),
                     vmin=-45, vmax=0, cmap="viridis")
    ax.set(xlabel="Record time (s)", ylabel="Relative to unpacked delay origin (ms)", title=title)
    fig.colorbar(mesh, ax=ax, label="Relative power (dB)")
    fig.savefig(out / "cir_heatmap.png", dpi=160)
    plt.close(fig)
    if spectrum is not None:
        _plot(out, "doppler.png", spectrum["frequency_hz"], _db(spectrum["psd"]),
              "Doppler frequency (Hz)", "Relative Doppler PSD (dB)", title)
        _plot(out, "temporal_correlation.png", temporal["lag_s"], temporal["correlation_magnitude"],
              "Lag (s)", "|R(Δt)|", title)
    if freq_response is not None:
        _plot(out, "frequency_response.png", freq_response[0] / 1e3, _db(freq_response[1]),
              "Passband frequency (kHz)", "Mean relative |H(f,t)|² (dB)", title)
    if noise is not None:
        sample = noise["generated_sample"]
        _plot(out, "noise_psd.png", np.asarray(sample["frequency_hz"]) / 1e3, np.asarray(sample["mean_psd"]),
              "Frequency (kHz)", "Normalized power / Hz", "Noisegen realization from fitted ambient model")


def analyze_channel(path, out, *, noise_path=None, receiver=0, bandwidth_hz=None, symbol_rate=2000.,
                    guard_seconds=1., noise_seed=42, diagnostics=False):
    info = inspect_channel(path, checksum=True)
    if not info["valid"]:
        raise ValueError(f"Invalid channel: {info['warnings']}")
    if not 0 <= receiver < info["receiver_count"]:
        raise ValueError("receiver index out of range")
    if not np.isfinite(symbol_rate) or symbol_rate <= 0:
        raise ValueError("symbol rate must be positive")
    lib_meta = info.get("meta") or {}
    codename = str(lib_meta.get("codename", Path(path).stem))
    site = BLACK_METADATA if codename == "black" else None
    band = bandwidth_hz if bandwidth_hz is not None else site["bandwidth_hz"] if site else None
    fs_delay, fs_time, carrier = (info["fs_delay_hz"], info["fs_time_hz"], info["carrier_hz"])
    if band is not None and (not np.isfinite(band) or not 0 < band <= fs_delay or carrier - band / 2 <= 0):
        raise ValueError("passband must fit the delay-domain sampling band and have positive lower edge")
    tracking = "official unpack applied once"
    if info["snapshot_count"] < 2 and not info["tracking_mode"] and "f_resamp" not in info["keys"]:
        # Official 0.10.0 unpack squeezes the time axis for a single snapshot.
        from data_adapters.uwa_channels import load_channel_arrays
        h = load_channel_arrays(path, receiver_indices=[receiver]).h
        tracking = "Single untracked stored snapshot; temporal metrics unavailable"
    else:
        with open_channel(path) as channel:
            h = official_unpack(fs_time, [receiver], channel).transpose(2, 1, 0)
    if h.ndim != 3 or h.shape[0] != info["snapshot_count"]:
        raise ValueError("unexpected unpacked CIR shape")
    info.update(codename=codename, selected_receiver=receiver, site=site, bandwidth_hz=band,
                passband_hz=[carrier - band / 2, carrier + band / 2] if band else None,
                bandwidth_provenance="ASSUMED" if bandwidth_hz is not None else "DATASET_METADATA" if site else "UNAVAILABLE",
                channel_file_sha256=file_digest(path, "sha256"), unpacked_shape=list(h.shape),
                provenance="MEASURED", tracking_application=tracking)
    noise = None
    if noise_path:
        noise_info = inspect_noise(noise_path, checksum=True)
        if not noise_info["valid"] or not np.isclose(noise_info["carrier_hz"], carrier):
            raise ValueError("noise model header is invalid or carrier does not match the channel")
        noise = analyze_noise_model(str(noise_path), seed=noise_seed)
        noise["metadata"] = {**noise_info, "sha256": file_digest(noise_path, "sha256"),
                             "provenance": "DATASET_METADATA"}
        noise["generated_sample"]["provenance"] = "DERIVED"
    policy = NoiseFloorPolicy()
    overall, samples, _ = _delay(h, fs_delay, fs_time, band, policy)
    time, spectrum, temporal = time_metrics(h, fs_time)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    windows = partition_recording(len(h), fs_time, guard_seconds)
    banks = {}
    splits = {}
    rows = []
    for name, (start, end) in windows.items():
        window = h[start:end]
        delay, _, _ = _delay(window, fs_delay, fs_time, band, policy)
        time_window, _, _ = time_metrics(window, fs_time)
        splits[name] = {"indices": [start, end], "interval_s": [start / fs_time, end / fs_time],
                        "delay": delay, "time": time_window, "provenance": "DERIVED"}
        if delay["valid_fraction"] and band:
            taps, delays, transform = quantize_taps(window, fs_delay, symbol_rate, policy)
            bank = out / f"surrogate_{name}.npz"
            np.savez_compressed(bank, taps=taps, delays=delays, fs_time=fs_time, symbol_rate=symbol_rate)
            banks[name] = {**transform, "path": bank.name, "sha256": file_digest(bank, "sha256")}
        for key in ("rms_delay_spread_s", "mean_excess_delay_s", "maximum_significant_excess_delay_s"):
            stats = delay[key]
            rows.append({"window": name, "parameter": key, "p05": stats["p05"], "p50": stats["median"],
                         "p95": stats["p95"], "count": stats["count"], "provenance": "DERIVED"})
        spread = time_window.get("doppler_rms_hz_2s_blocks")
        if spread:
            rows.append({"window": name, "parameter": "doppler_rms_hz_2s_blocks", "p05": spread["p05"],
                         "p50": spread["median"], "p95": spread["p95"], "count": spread["count"], "provenance": "DERIVED"})
    response = None
    band_response = None
    if band and np.any(samples.valid):
        fft = np.fft.fftshift(np.fft.fft(h[:, 0, :], n=max(512, h.shape[-1]), axis=-1), axes=-1)
        frequency = np.fft.fftshift(np.fft.fftfreq(fft.shape[-1], 1 / fs_delay))
        select = np.abs(frequency) <= band / 2
        band_response = (carrier + frequency[select], fft[:, select])
        response = (band_response[0], np.mean(np.abs(band_response[1])**2, axis=0))
        np.savez_compressed(out / "frequency_response.npz", frequency_hz=band_response[0], response=band_response[1])
    _artifacts(out, h, info, samples, temporal, spectrum, noise, response, splits)
    if rows:
        write_csv(out / "window_statistics.csv", rows)
    write_csv(out / "pdp.csv", [{"delay_s": d, "mean_power": p, "provenance": "DERIVED"}
                                for d, p in zip(samples.delay_s, samples.pdp)])
    nominal = splits.get("train", {}).get("delay", {}).get("rms_delay_spread_s", {}).get("median")
    mismatch = splits.get("test", {}).get("delay", {}).get("rms_delay_spread_s", {}).get("median")
    profile = {"status": "MEASURED" if np.any(samples.valid) else "NOT_AVAILABLE", "channel": info,
               "noise": noise, "delay": overall, "time": time, "windows": splits,
               "domain_shift": {"test_minus_train_median_rms_delay_s": mismatch - nominal
                                if nominal is not None and mismatch is not None else None},
               "guard_s_between_windows": guard_seconds, "analysis_provenance": "DERIVED",
               "noise_floor_policy": vars(policy), "surrogate_banks": banks, "symbol_rate_sps": symbol_rate,
               "unpack_signature": str(inspect.signature(__import__("uwa_channels").unpack)),
               "limitations": ["Single recording and chosen receiver; adjacent windows share the same deployment",
                               "Doppler is tap-domain motion/variation and does not identify radial velocity",
                               "Unpacked delay origin includes an official buffer and is not time of flight",
                               "Noise PSD is a generated realization in normalized units",
                               "Coherence bandwidth is a PDP-based approximation within the available band"]}
    if diagnostics:
        from analysis.channel_validation import analyze_validation
        profile["validation"] = analyze_validation(
            path, out, restored=h, info=info, noise=noise, windows=splits, banks=banks, symbol_rate=symbol_rate,
            policy=policy, in_band_response=band_response)
    json_file(out / "channel_profile.json", profile)
    return profile
