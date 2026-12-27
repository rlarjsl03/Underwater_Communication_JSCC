"""Provenance-tagged environment profiles without cross-site imputation."""

from data_adapters.metadata import CAMERA_ALIGNED_EXPORT, describe, numeric


ENVIRONMENT = [
    ("turbidity", "NTU", "Optical visibility and contrast", "Optional synthetic optical sensitivity only",
     "No synchronized NTU measurement identified"),
    ("water_temperature", "°C", "Acoustic sound speed and absorption", "Independent environment profile",
     "Temperature message alone does not identify calibrated water temperature"),
    ("salinity", "practical salinity or g/kg", "Sound speed with pressure and temperature", "Independent environment profile",
     "No local operational salinity log identified"),
    ("auv_depth", "m", "Vehicle position below the surface", "Audit only; not bathymetry or acoustic geometry",
     "SubPipe vehicle depth and Black Tx/Rx depths are independent"),
    ("current_or_relative_velocity", "m/s", "Vehicle/scene motion; link geometry determines radial Doppler",
     "Audit local velocity messages separately; communication motion from Black only",
     "WaterVelocity and EstimatedState do not identify the Tx/Rx radial speed"),
    ("ambient_acoustic_noise", "normalized power (band integral)", "Acoustic receiver disturbance",
     "Inspect site noise model; evaluate controlled complex Gaussian SNR",
     "A fitted noise model can generate PSD realizations; hydrophone samples and absolute calibration are unavailable"),
]


def _observation_details(records, synthetic):
    time_bases = sorted({record["time_basis"] for record in records})
    source_provenance = "UNAVAILABLE"
    if synthetic:
        source_provenance = "SYNTHETIC"
    elif CAMERA_ALIGNED_EXPORT in time_bases or all(record["name"] == "EstimatedState" for record in records):
        source_provenance = "DERIVED"
    return {
        "source_provenance": source_provenance,
        "source_time_basis": "; ".join(time_bases),
        "source_time_method": "; ".join(sorted({record["method_source"] for record in records
                                                if record["method_source"]})),
        "time_location": "; ".join(sorted({chunk for record in records
                                           for chunk in (record["source_chunks"] or [record["chunk"]])})),
    }


def environment_profile(telemetry, channel_profile=None, synthetic=False):
    prefix = "SYNTHETIC" if synthetic else "DERIVED"
    result = []
    for name, unit, affects, entry, limitations in ENVIRONMENT:
        row = {"name": name, "value": None, "unit": unit, "sensor": "", "time_location": "",
               "source": "", "provenance": "UNAVAILABLE", "source_provenance": "UNAVAILABLE",
               "missing_rate": 1.0, "what_it_affects": affects, "how_it_enters_experiment": entry,
               "limitations": limitations}
        if name == "auv_depth":
            depth_records = [r for r in telemetry if r["name"] == "Depth" and {"value", "depth"} & r["fields"].keys()]
            values = [numeric(row.get("value", row.get("depth"))) for r in depth_records for row in r["all_rows"]]
            if any(v is not None for v in values):
                row.update(describe(values), provenance=prefix,
                           source="; ".join(r["path"] for r in depth_records), sensor="Depth log",
                           **_observation_details(depth_records, synthetic))
        if name == "current_or_relative_velocity":
            velocity = [r for r in telemetry if r["name"] == "WaterVelocity" and {"x", "y", "z"} <= r["fields"].keys()]
            magnitudes = []
            for record in velocity:
                for raw in record["all_rows"]:
                    components = [numeric(raw.get(axis)) for axis in ("x", "y", "z")]
                    magnitudes.append(sum(value**2 for value in components)**.5
                                      if all(value is not None for value in components) else None)
            magnitude_stats = describe(magnitudes)
            if magnitude_stats["count"]:
                row.update(magnitude_stats, value="Device-relative-to-water speed magnitude",
                           sensor="IMC WaterVelocity export",
                           source="; ".join(record["path"] for record in velocity),
                           provenance=prefix, **_observation_details(velocity, synthetic))
        if name == "ambient_acoustic_noise" and channel_profile and channel_profile.get("noise"):
            noise = channel_profile["noise"]
            power = noise["generated_sample"]["in_band_power"]
            value = f"alpha={noise['alpha']}; sample in-band power={power:.8g}" if power is not None else (
                f"alpha={noise['alpha']}; conventional finite-variance power unavailable")
            row.update(value=value,
                       source=noise["metadata"]["path"], sensor="Fitted array noise model",
                       time_location=channel_profile["channel"]["codename"], missing_rate=None,
                       provenance="DERIVED", source_provenance="DATASET_METADATA")
        result.append(row)
    for record in telemetry:
        for field, unit in record["fields"].items():
            values = [numeric(row.get(field)) for row in record["all_rows"]]
            stats = describe(values)
            result.append({"name": f"{record['name']}.{field}", "value": None, "unit": unit,
                           "sensor": record["sensor"],
                           "source": record["path"], "provenance": prefix if stats["count"] else "UNAVAILABLE",
                           **_observation_details([record], synthetic),
                           "what_it_affects": "Vehicle state / observation context",
                           "how_it_enters_experiment": "Audit and timestamp match only",
                           "limitations": ("Header unit retained; numeric pressure magnitude requires calibration"
                                           if record["name"] == "Pressure" else
                                           "Physical units or sensor identity unverified" if unit == "unknown" else
                                           "CSV lacks IMC source entity and validity flags"),
                           **stats})
    return result
