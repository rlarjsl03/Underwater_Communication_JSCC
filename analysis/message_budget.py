"""Separate local representations from channel use and airtime."""

from data_adapters.metadata import describe, export_cadence


def message_budget(frames, telemetry, *, symbol_rate, k, synthetic=False, acquisition=None):
    if symbol_rate <= 0 or k <= 0:
        raise ValueError("symbol rate and k must be positive")
    provenance = "SYNTHETIC" if synthetic else "DERIVED"
    rows = []
    local_gap = describe([row["frame_gap_s"] for row in frames])["median"]
    source_channels = (acquisition or {}).get("chunks_in_archive", {})
    archive_gap = next(iter(source_channels.values())).get("cam0_median_gap_s") if len(source_channels) == 1 else None
    for name, column in (("Cam0 compressed file", "image_bytes"), ("Native RGB8", "rgb8_bytes"),
                         ("PNG reference label", "label_bytes")):
        values = [row.get(column) for row in frames]
        if any(value is not None for value in values):
            rows.append({"priority": "P3" if column == "label_bytes" else "P1", "message": name,
                         "representation_bytes": describe(values)["median"], "unit": "bytes",
                         "cadence_s": local_gap if column != "label_bytes" else None,
                         "cadence_basis": "locally audited Cam0 frames" if column != "label_bytes" else None,
                         "archive_cam0_frame_interval_s": archive_gap if column != "label_bytes" else None,
                         "archive_cadence_provenance": "DATASET_METADATA" if archive_gap and column != "label_bytes" else None,
                         "provenance": provenance, "limitations": "Local audit sample cadence and archive cadence are distinct"})
    for record in telemetry:
        if record["name"] not in {"Depth", "Altitude", "EstimatedState"} or not record["fields"]:
            continue
        group = ", ".join(record["source_chunks"] or [record["chunk"]])
        rows.append({"priority": "P0", "message": f"{group}/{record['name']}",
                     "representation_bytes": 8 + 4 * len(record["fields"]), "unit": "bytes",
                     "cadence_s": export_cadence(record), "provenance": "ASSUMED",
                     "cadence_provenance": provenance, "cadence_basis": record["time_basis"],
                     "native_sensor_cadence_s": None, "native_sensor_cadence_provenance": "UNAVAILABLE",
                     "limitations": "Timestamp64 + float32 per field. Cadence is that of exported rows; "
                                    "native sensor sampling, headers, and FEC are outside this estimate."})
    rows.extend([
        {"priority": "P1", "message": "128×128 RGB float32 model input", "representation_bytes": 3 * 128**2 * 4,
         "unit": "bytes", "provenance": "CONTROLLED"},
        {"priority": "P2", "message": "Semantic feature [64,16,16] float32", "representation_bytes": 64 * 16**2 * 4,
         "unit": "bytes", "provenance": "CONTROLLED"},
        {"priority": "P2", "message": "Encoded packet [k] complex64 buffer", "representation_bytes": 8 * k,
         "unit": "bytes", "channel_uses": k, "assumed_symbol_rate_sps": symbol_rate,
         "payload_duration_s": k / symbol_rate, "provenance": "ASSUMED",
         "limitations": "Buffer bytes are in-memory I/Q. Duration excludes transport, pilot, guard and filter overhead."},
    ])
    return rows
