"""Export controlled conditions and measured-derived surrogate candidates."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from data_adapters.uwa_channels import file_digest


CANDIDATE_K = (512, 1024, 2048)
SNR_DB = (0., 5., 10., 15., 20.)
RRC_ROLLOFF = .25
WINDOWS = ("train", "val", "matched", "test")


def link_checks(*, k, symbol_rate, carrier, measured_bandwidth, passband_sample_rate, rolloff,
                guard_symbols, max_significant_delay_s, coherence_s, record_window_s, surrogate_delay_symbols=0):
    if (not isinstance(k, int) or k <= 0 or not 0 <= rolloff <= 1
            or not isinstance(guard_symbols, int) or guard_symbols < 0
            or not isinstance(surrogate_delay_symbols, int) or surrogate_delay_symbols < 0
            or not all(math.isfinite(v) and v > 0 for v in
                       (symbol_rate, carrier, measured_bandwidth, passband_sample_rate, record_window_s))
            or (max_significant_delay_s is not None
                and (not math.isfinite(max_significant_delay_s) or max_significant_delay_s < 0))):
        raise ValueError("invalid packet, band, pulse-shaping or sample-rate candidate")
    occupied = (1 + rolloff) * symbol_rate
    low, high = carrier - occupied / 2, carrier + occupied / 2
    payload = k / symbol_rate
    required_guard = (max(math.ceil(max_significant_delay_s * symbol_rate), surrogate_delay_symbols)
                      if max_significant_delay_s is not None else None)
    nominal_packet = (k + guard_symbols) / symbol_rate
    checks = {
        "hypothetical_occupied_bandwidth_hz": occupied, "passband_hz": [low, high],
        "hypothetical_rrc_rolloff": rolloff, "hypothetical_passband_sample_rate_hz": passband_sample_rate,
        "payload_s": payload, "guard_symbols": guard_symbols, "minimum_delay_guard_symbols": required_guard,
        "surrogate_delay_symbols": surrogate_delay_symbols,
        "payload_plus_guard_s": nominal_packet,
        "band_fits": occupied <= measured_bandwidth and low > 0,
        "sample_rate_fits": high < passband_sample_rate / 2,
        "guard_fits": guard_symbols >= required_guard if required_guard is not None else None,
        "record_window_fits": nominal_packet <= record_window_s,
        "packet_to_coherence_ratio": payload / coherence_s if coherence_s else None,
        "provenance": "ASSUMED",
    }
    checks["candidate_fits"] = all(checks[key] is True for key in
                                   ("band_fits", "sample_rate_fits", "guard_fits", "record_window_fits"))
    return checks


def _packet_candidates(data):
    """Evaluate a train-selected guard on each window, then report a post-audit envelope."""
    info = data["channel"]
    if info.get("bandwidth_hz") is None:
        raise ValueError("Measured candidate checks need a documented passband")
    rate = data["symbol_rate_sps"]
    previous_end = 0.
    window_inputs = {}
    requirements = {}
    for name in WINDOWS:
        window = data["windows"][name]
        start, end = window["interval_s"]
        if (not math.isfinite(start) or not math.isfinite(end) or start < previous_end
                or start >= end or end > info["duration_s"] + 1e-9):
            raise ValueError("CIR windows must be ordered, disjoint and inside the measured record")
        previous_end = end
        observed = window["delay"]["maximum_significant_excess_delay_s"]["p95"]
        delays = data["surrogate_banks"][name]["delays_symbols"]
        if observed is None or not delays:
            raise ValueError(f"Delay support unavailable for window {name}")
        delay_symbols = max(delays)
        requirements[name] = max(math.ceil(observed * rate), delay_symbols)
        window_inputs[name] = {"max_significant_delay_s": observed, "surrogate_delay_symbols": delay_symbols,
                               "coherence_s": window["time"].get("coherence_time_s"), "record_window_s": end - start}
    nominal_guard = requirements["train"]
    envelope_guard = max(requirements.values())
    common = {"symbol_rate": rate, "carrier": info["carrier_hz"], "measured_bandwidth": info["bandwidth_hz"],
              "passband_sample_rate": 96e3, "rolloff": RRC_ROLLOFF}
    checks = {}
    for name, inputs in window_inputs.items():
        checks[name] = {
            "train_selected_guard": {k: link_checks(k=k, guard_symbols=nominal_guard, **common, **inputs)
                                     for k in CANDIDATE_K},
            "post_audit_envelope_guard": {k: link_checks(k=k, guard_symbols=envelope_guard, **common, **inputs)
                                         for k in CANDIDATE_K},
        }
    return checks, {"train_selected_guard_symbols": nominal_guard, "post_audit_envelope_guard_symbols": envelope_guard,
                    "required_guard_symbols_by_window": requirements,
                    "criterion": "Max of ceil(window p95 significant delay × symbol rate) and latest retained surrogate tap",
                    "scope": "Hypothetical waveform check. The post-audit envelope uses held-out windows."}


def export_profiles(data, profile_path, out):
    if data.get("status") != "MEASURED" or not set(WINDOWS) <= data.get("surrogate_banks", {}).keys():
        raise ValueError("measured export needs four nonempty, disjoint measured-derived CIR banks")
    info = data["channel"]
    rate = data["symbol_rate_sps"]
    checks, guards = _packet_candidates(data)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    windows = {}
    for name, bank in data["surrogate_banks"].items():
        bank_path = (Path(profile_path).resolve().parent / bank["path"]).resolve()
        if not bank_path.is_file():
            raise FileNotFoundError(bank_path)
        if file_digest(bank_path, "sha256") != bank["sha256"]:
            raise ValueError(f"CIR bank SHA-256 differs from the analyzed file: {bank_path}")
        windows[name] = {"kind": "measured_surrogate", "provenance": "DERIVED",
                         "channel_scope": "MEASURED-DERIVED SURROGATE", "window": name,
                         "recording_sha256": info["channel_file_sha256"], "bank_sha256": bank["sha256"],
                         "bank_path": bank_path.relative_to(Path.cwd()).as_posix()
                         if bank_path.is_relative_to(Path.cwd()) else str(bank_path),
                         "symbol_rate_sps": rate, "interval_s": data["windows"][name]["interval_s"],
                         "carrier_hz": info["carrier_hz"], "bandwidth_hz": info["bandwidth_hz"],
                         "normalized_mean_tap_power": bank["normalized_mean_tap_power"],
                         "delays_symbols": bank["delays_symbols"],
                         "rms_delay_spread_s_observed_median": data["windows"][name]["delay"]["rms_delay_spread_s"]["median"],
                         "rms_delay_spread_s_surrogate_pdp": bank["pdp_rms_delay_s"],
                         "doppler_spread_hz_observed": data["windows"][name]["time"].get("spread_rms_hz"),
                         "time_interpolation": "Linear complex gains from unpacked CIR snapshots, per packet"}
    common = {"scope": "MEASURED-DERIVED SURROGATE", "disabled_replay": True,
              "source_channel": info["codename"], "source_recording_sha256": info["channel_file_sha256"],
              "computed_candidate_checks": checks["train"]["train_selected_guard"],
              "window_candidate_checks": checks, "guard_summary": guards,
              "training_snr_db_candidate": 10., "evaluation_snr_db_candidates": list(SNR_DB),
              "rationale": ["The nominal guard uses only the training window. Held-out checks use it unchanged.",
                            f"{rate:g} sym/s is an experiment control inside the reported passband",
                            "No optimized k or SNR is inferred from the recording",
                            "RRC assumptions apply to a candidate waveform; the surrogate has no modem",
                            "Per-frame receive-SNR control removes absolute attenuation from the comparison"]}
    nominal = {**common, "profiles": {name: windows[name] for name in ("train", "val", "matched")}}
    mismatch = {**common, "profiles": {"test": windows["test"]}}
    for location, config in ((out, nominal), (out.with_name("measured_mismatch.yaml"), mismatch)):
        location.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return nominal, mismatch
