"""Diagnostics for tracking, equal-resolution comparison, and surrogate error."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import next_fast_len

from analysis.cir_metrics import calculate_delay_metrics, coherence_bandwidth_from_pdp, distribution_summary
from analysis.doppler import doppler_spectrum
from data_adapters.subpipe_segmentation import write_csv
from data_adapters.uwa_channels import load_channel_arrays
from recommend.parameter_profiles import RRC_ROLLOFF


def empirical_frequency_coherence(response, frequencies_hz):
    """Estimate coherence directly from pairs of frequency bins within the passband."""
    h = np.asarray(response)
    freq = np.asarray(frequencies_hz)
    if (h.ndim != 2 or h.shape[0] == 0 or h.shape[1] != freq.size or freq.ndim != 1
            or freq.size < 3 or not np.iscomplexobj(h) or not np.isfinite(h).all()):
        raise ValueError("expected finite complex [time, frequency] with at least three frequency bins")
    spacing = np.diff(freq)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0) or not np.allclose(spacing, spacing[0]):
        raise ValueError("frequency bins must be uniformly spaced and increasing")
    power = np.sum(np.abs(h) ** 2, axis=0)
    if not np.any(power):
        return None

    # This FFT yields the sum of the linear frequency-domain pair products at each lag.
    bins = freq.size
    size = next_fast_len(2 * bins - 1)
    transformed = np.fft.fft(h, n=size, axis=1)
    lag_products = np.fft.ifft(np.sum(np.abs(transformed) ** 2, axis=0))
    lags = np.arange(bins // 2 + 1)
    cumulative = np.r_[0., np.cumsum(power)]
    den = np.sqrt(np.maximum(cumulative[bins - lags] * (cumulative[bins] - cumulative[lags]), 0.))
    rho = np.full(len(lags), np.nan)
    np.divide(np.abs(lag_products[lags]), den, out=rho, where=den > 0)
    rho = np.clip(rho, 0., 1.)
    separation = lags * spacing[0]
    crossings = {}
    for level in (.9, .5):
        below = np.flatnonzero(rho <= level)
        crossings[f"bc_at_{level:g}_hz"] = float(separation[below[0]]) if len(below) else None
    return {**crossings, "frequency_separation_hz": separation, "correlation_magnitude": rho,
            "maximum_usable_lag_hz": float(separation[np.flatnonzero(np.isfinite(rho))[-1]]),
            "frequency_bin_resolution_hz": float(spacing[0]),
            "definition": "Magnitude of summed conjugate frequency-pair products normalized by "
                          "the two paired energies. Only lags with at least half the original bins are used."}


def _doppler(h, rate, segment_samples):
    power = np.mean(np.abs(h[:, 0]) ** 2, axis=0)
    count = min(3, int(np.count_nonzero(power)))
    if not count or len(h) < segment_samples:
        return None
    highest = np.argsort(power)[-count:]
    return doppler_spectrum(h[:, 0, highest], rate, segment_samples=segment_samples)


def surrogate_rms_delays(taps, delays, symbol_rate):
    dt = np.asarray(delays) / symbol_rate
    energy = np.abs(taps.astype(np.complex128)) ** 2
    total = energy.sum(axis=1)
    valid = total > 0
    delay = np.full(total.shape, np.nan)
    np.divide(energy @ dt, total, out=delay, where=valid)
    variance = np.full(total.shape, np.nan)
    np.divide(np.sum(energy * (dt - delay[:, None]) ** 2, axis=1), total, out=variance, where=valid)
    return np.sqrt(np.maximum(variance, 0.))


def _noise_band_rows(noise, carrier, channel_bandwidth, symbol_rate, rolloff):
    if not noise or not noise["variance_defined"] or channel_bandwidth is None:
        return []
    generated = noise["generated_sample"]
    frequency = np.asarray(generated["frequency_hz"])
    density = np.asarray(generated["mean_psd"])
    model_band = noise["metadata"]["bandwidth_hz"]
    edges = (
        ("fitted_noise_model", model_band),
        ("declared_acoustic_passband", channel_bandwidth),
        ("hypothetical_occupied_signal_band", symbol_rate * (1 + rolloff)),
    )
    rows = []
    for name, width in edges:
        low, high = carrier - width / 2, carrier + width / 2
        if not frequency[0] <= low < high <= frequency[-1]:
            continue
        interior = frequency[(frequency > low) & (frequency < high)]
        grid = np.r_[low, interior, high]
        power = float(np.trapezoid(np.interp(grid, frequency, density), grid))
        rows.append({"band": name, "low_hz": low, "high_hz": high, "band_integrated_power": power,
                     "mean_psd_in_band": power / width, "power_unit": "normalized variance",
                     "realization_seed": generated["seed"], "sample_count": generated["sample_count"],
                     "provenance": "DERIVED"})
    return rows


def _plot_frequency_coherence(out, empirical, pdp):
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    selected = pdp["frequency_separation_hz"] <= empirical["maximum_usable_lag_hz"]
    ax.plot(pdp["frequency_separation_hz"][selected], pdp["correlation_magnitude"][selected],
            label="PDP Fourier approximation", color="#b8591d")
    ax.plot(empirical["frequency_separation_hz"], empirical["correlation_magnitude"],
            label="In-band complex H(f,t) pairs", color="#116677")
    for level in (.9, .5):
        ax.axhline(level, linestyle=":", linewidth=.8, color="#6a7380")
    ax.set(xlabel="Frequency separation (Hz)", ylabel="Correlation magnitude", ylim=(0, 1.02))
    ax.legend(loc="upper right", frameon=True, framealpha=1, facecolor="white", edgecolor="none")
    ax.grid(alpha=.22)
    fig.savefig(out / "coherence_bandwidth.png", dpi=160)
    plt.close(fig)


def analyze_validation(path, out, *, restored, info, noise, windows, banks, symbol_rate, policy,
                       in_band_response=None, rolloff=RRC_ROLLOFF):
    """Audit the stored array, the selected restored receiver and the window controls."""
    out = Path(out)
    raw = load_channel_arrays(path)
    receiver = info["selected_receiver"]
    array_metrics = calculate_delay_metrics(raw.h, raw.fs_delay_hz, policy)
    raw_energy = np.mean(np.sum(np.abs(raw.h) ** 2, axis=-1), axis=0)
    observed = float(raw_energy.sum())
    nsd = float(raw.metadata.get("nsd", 2.))
    expected = raw.h.shape[1] / nsd if np.isfinite(nsd) and nsd > 0 else None
    array_rows = []
    for index, energy in enumerate(raw_energy):
        delay = distribution_summary(array_metrics.rms_delay_spread_s[:, index])
        array_rows.append({"receiver_index": index, "mean_stored_tap_energy": float(energy),
                           "array_energy_fraction": float(energy / observed) if observed else None,
                           "stored_rms_delay_median_s": delay["median"],
                           "valid_stored_snapshot_count": delay["count"], "provenance": "DERIVED"})
    write_csv(out / "stored_array_diagnostics.csv", array_rows)

    common_samples = min([round(2 * raw.fs_time_hz), len(restored)]
                         + [end - start for start, end in (window["indices"] for window in windows.values())])
    tracking_rows, tracking_field = [], None
    raw_receiver = raw.h[:, receiver:receiver + 1, :]
    for source, h in (("stored_h_hat", raw_receiver), ("official_unpack", restored)):
        delay = calculate_delay_metrics(h, raw.fs_delay_hz, policy)
        spectrum = _doppler(h, raw.fs_time_hz, common_samples) if common_samples >= 8 and np.any(h) else None
        tracking_rows.append({"processing": source, "receiver_index": receiver, "delay_bin_count": h.shape[2],
                              "mean_tap_energy": float(np.mean(np.sum(np.abs(h) ** 2, axis=-1))),
                              "rms_delay_median_s": distribution_summary(delay.rms_delay_spread_s)["median"],
                              "doppler_rms_equal_welch_hz": spectrum["spread_rms_hz"] if spectrum else None,
                              "provenance": "DERIVED"})
    write_csv(out / "tracking_comparison.csv", tracking_rows)
    if raw.tracking_name and raw.tracking_phase_rad is not None:
        phase = np.unwrap(raw.tracking_phase_rad[:, receiver])
        equivalent_hz = np.diff(phase) * raw.tracking_sample_rate_hz / (2 * np.pi)
        tracking_field = {"field": raw.tracking_name, "phase_rate_samples_per_s": raw.tracking_sample_rate_hz,
                          "phase_rate_equivalent_hz": distribution_summary(equivalent_hz), "provenance": "DERIVED",
                          "description": "Field-only derivative. Official unpack already applies tracking to the CIR."}
        if raw.tracking_name == "phi_hat":
            drift_s = -phase / (2 * np.pi * raw.carrier_hz)
            tracking_field["common_delay_drift_s"] = distribution_summary(drift_s)

    empirical = None
    if in_band_response is not None and in_band_response[0].size >= 3:
        frequency_hz, response = in_band_response
        empirical = empirical_frequency_coherence(response, frequency_hz)
        if empirical is not None:
            pdp = np.mean(np.abs(restored[:, 0]) ** 2, axis=0)
            if pdp.size > 1:
                approximation = coherence_bandwidth_from_pdp(
                    pdp, raw.fs_delay_hz, max_separation_hz=info["bandwidth_hz"])
            else:
                approximation = {"frequency_separation_hz": empirical["frequency_separation_hz"],
                                 "correlation_magnitude": np.ones_like(empirical["correlation_magnitude"])}
            _plot_frequency_coherence(out, empirical, approximation)
            write_csv(out / "frequency_coherence.csv", [
                {"frequency_separation_hz": float(delta), "empirical_correlation": float(rho) if np.isfinite(rho) else None,
                 "pdp_approximation_correlation": float(np.interp(delta, approximation["frequency_separation_hz"],
                                                                   approximation["correlation_magnitude"])),
                 "provenance": "DERIVED"}
                for delta, rho in zip(empirical["frequency_separation_hz"], empirical["correlation_magnitude"])
            ])
            empirical = {key: value for key, value in empirical.items()
                         if key not in {"frequency_separation_hz", "correlation_magnitude"}}
    window_rows = []
    for name, window in windows.items():
        start, end = window["indices"]
        h = restored[start:end]
        time = window["time"]
        spectrum = _doppler(h, raw.fs_time_hz, common_samples) if common_samples >= 8 and np.any(h) else None
        row = {"window": name, "start_s": window["interval_s"][0], "end_s": window["interval_s"][1],
               "native_doppler_rms_hz": time.get("spread_rms_hz"),
               "common_welch_doppler_rms_hz": spectrum["spread_rms_hz"] if spectrum else None,
               "common_welch_resolution_hz": spectrum["frequency_resolution_hz"] if spectrum else None,
               "coherence_time_s": time.get("coherence_time_s"),
               "observed_rms_delay_median_s": window["delay"]["rms_delay_spread_s"]["median"],
               "provenance": "DERIVED"}
        if name in banks:
            bank = banks[name]
            with np.load(out / bank["path"], allow_pickle=False) as samples:
                measured = calculate_delay_metrics(h, raw.fs_delay_hz, policy).rms_delay_spread_s[:, 0]
                approximated = surrogate_rms_delays(samples["taps"], samples["delays"], symbol_rate)
                error = distribution_summary(np.abs(approximated - measured))
            row.update(surrogate_rms_delay_median_s=distribution_summary(approximated)["median"],
                       median_absolute_snapshot_delay_error_s=error["median"],
                       p95_absolute_snapshot_delay_error_s=error["p95"],
                       relative_linear_interpolation_rms=bank["alternate_snapshot_interpolation_relative_rms"],
                       retained_corrected_energy_fraction=bank["retained_corrected_energy_fraction"],
                       required_surrogate_delay_symbols=max(bank["delays_symbols"]))
        window_rows.append(row)
    if window_rows:
        write_csv(out / "window_validation.csv", window_rows)
    noise_bands = _noise_band_rows(noise, info["carrier_hz"], info["bandwidth_hz"], symbol_rate, rolloff)
    if noise_bands:
        write_csv(out / "noise_band_power.csv", noise_bands)
    measured_comparable = {row["window"]: row["common_welch_doppler_rms_hz"] for row in window_rows}
    differences = {f"{name}_minus_train_common_welch_doppler_rms_hz": value - measured_comparable["train"]
                   for name, value in measured_comparable.items()
                   if name != "train" and value is not None and measured_comparable.get("train") is not None}
    return {"array_stored_normalization": {"observed_mean_total_tap_energy": observed,
                                           "expected_receivers_divided_by_nsd": expected,
                                           "relative_difference": (observed - expected) / expected if expected else None,
                                           "provenance": "DERIVED"},
            "tracking_comparison": tracking_rows, "tracking_field": tracking_field,
            "common_welch_segment_samples": common_samples if common_samples >= 8 else None,
            "common_welch_comparison": differences, "empirical_frequency_coherence": empirical,
            "window_diagnostics": window_rows, "generated_noise_bands": noise_bands,
            "scope": "Single recording. Array entries and time windows share the same deployment."}
