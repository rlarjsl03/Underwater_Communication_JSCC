"""Read and time-match the SubPipe telemetry fields supported by the audit."""

from __future__ import annotations

from bisect import bisect_left
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

import numpy as np


CAMERA_ALIGNED_EXPORT = "SUBPIPE_CAMERA_ALIGNED_INTERPOLATION"
TIMESTAMP_EXPORT = "CSV_TIMESTAMP_BASIS_UNVERIFIED"
SUBPIPE_SENSOR_METHOD = "https://publications.rwth-aachen.de/record/980063/files/980063.pdf#page=3"


SOURCES = {
    "Depth": ("Depth log", {"value": "m", "depth": "m"}),
    "Altitude": ("DVL altitude export", {"value": "m", "altitude": "m", "dvl_beam_0": "m",
                                        "dvl_beam_1": "m", "dvl_beam_2": "m", "dvl_beam_3": "m",
                                        "dvl_filtered": "unknown"}),
    "EstimatedState": ("IMC EstimatedState navigation solution",
                       {"lat": "rad", "lon": "rad", "height": "m", "x": "m", "y": "m", "z": "m",
                        "phi": "rad", "theta": "rad", "psi": "rad", "u": "m/s", "v": "m/s", "w": "m/s",
                        "vx": "m/s", "vy": "m/s", "vz": "m/s", "p": "rad/s", "q": "rad/s", "r": "rad/s",
                        "depth": "m", "alt": "m"}),
    "Temperature": ("Temperature message; source entity retained when present", {}),
    "WaterVelocity": ("WaterVelocity message", {"x": "m/s", "y": "m/s", "z": "m/s"}),
    "Pressure": ("Pressure message", {}),
}


def timestamp_seconds(value):
    try:
        stamp = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    if not stamp.is_finite():
        return None
    # Explicit digit lengths distinguish Unix epoch s, ms, us and ns in raw filenames/logs.
    for digits, divisor in ((19, 10**9), (16, 10**6), (13, 10**3)):
        if stamp >= 10**(digits - 1):
            return float(stamp / divisor)
    return float(stamp)


def _clean(name):
    name = re.sub(r"\([^)]*\)|\[[^]]*\]", "", name).strip().casefold()
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def numeric(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def describe(values):
    sample = np.asarray([v for v in values if v is not None], dtype=float)
    quantiles = np.quantile(sample, [0, .05, .5, .95, .99, 1]).tolist() if len(sample) else [None] * 6
    return dict(zip(("min", "p05", "median", "p95", "p99", "max"), quantiles),
                count=len(sample), missing_rate=1 - len(sample) / len(values) if len(values) else None)


def read_telemetry(chunks, root):
    records = []
    for chunk in chunks:
        local = {path.stem.casefold(): path for path in chunk.glob("*.csv")}
        for name, (sensor, units) in SOURCES.items():
            path = local.get(name.casefold())
            if path is None:
                continue
            with path.open(encoding="utf-8-sig", newline="") as fh:
                probe = fh.read(4096)
                fh.seek(0)
                first = probe.split("\n", 1)[0]
                dialect = max((",", ";", "\t"), key=first.count)
                reader = csv.DictReader(fh, delimiter=dialect)
                headers = {col: _clean(col) for col in reader.fieldnames or []}
                rows = [{key: row[column] for column, key in headers.items()} for row in reader]
            time_col = next((c for c in headers.values() if c in {
                "timestamp", "timestamp_s", "time", "time_s", "ts", "unix_timestamp", "time_stamp"}), None)
            indexed = []
            if time_col:
                indexed = [(timestamp_seconds(row[time_col]), row) for row in rows]
                indexed = sorted((item for item in indexed if item[0] is not None), key=lambda item: item[0])
            fields = {}
            for column, key in headers.items():
                if key not in units and key not in {"value", "temperature", "pressure", "vx", "vy", "vz", "x", "y", "z"}:
                    continue
                explicit = re.search(r"\(([^)]+)\)\s*$", column)
                unit = explicit.group(1) if explicit else units.get(key, "unknown")
                fields[key] = "°C" if unit.casefold() == "°c" else unit
            image_refs = [(Path(str(row["image"]).replace("\\", "/")), ts, row)
                          for ts, row in indexed if row.get("image")]
            image_times = {path.stem: (ts, row) for path, ts, row in image_refs}
            source_chunks = {part for image, _, _ in image_refs for part in image.parts
                             if re.fullmatch(r"Chunk\d+", part, re.I)}
            camera_keys = sum(image.parent.name.casefold() == "cam0_images" and timestamp_seconds(image.stem) is not None
                              for image, _, _ in image_refs)
            basis = CAMERA_ALIGNED_EXPORT if indexed and camera_keys == len(indexed) else TIMESTAMP_EXPORT
            records.append({"chunk": chunk.name, "name": name, "sensor": sensor,
                            "path": path.relative_to(root).as_posix(), "fields": fields, "headers": headers,
                            "time_field": time_col, "all_rows": rows, "indexed": indexed,
                            "times": [time for time, _ in indexed], "image_times": image_times,
                            "source_chunks": sorted(source_chunks), "time_basis": basis,
                            "method_source": SUBPIPE_SENSOR_METHOD if basis == CAMERA_ALIGNED_EXPORT else None})
    return records


def match_telemetry(record, time_s, tolerance_s, image_stem=None):
    times = record["times"]
    if time_s is None or not times:
        return None
    exact = record["image_times"].get(image_stem)
    if exact:
        matched_time, row = exact
        method = "image_key"
    else:
        pos = bisect_left(times, time_s)
        position = min(range(max(0, pos - 1), min(len(times), pos + 1)), key=lambda i: abs(times[i] - time_s))
        matched_time, row = record["indexed"][position]
        method = "nearest_timestamp"
    dt = matched_time - time_s
    if abs(dt) > tolerance_s:
        return None
    return {"dt_s": dt, "time_s": matched_time, "method": method, "time_basis": record["time_basis"],
            "values": {column: numeric(row[column]) for column in record["fields"]}}


def export_cadence(record):
    gaps = np.diff(record["times"])
    positive = gaps[gaps > 0]
    return float(np.median(positive)) if len(positive) else None
