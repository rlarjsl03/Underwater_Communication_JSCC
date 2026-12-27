"""Protect the distinction between SubPipe camera exports and native measurements."""

from pathlib import Path

import pytest

from analysis.environment import environment_profile
from analysis.message_budget import message_budget
from data_adapters.metadata import CAMERA_ALIGNED_EXPORT, match_telemetry, read_telemetry


def test_published_camera_key_alignment_preserves_interpolation_provenance(tmp_path: Path):
    folder = tmp_path / "DATA"
    folder.mkdir()
    for sensor, fields in (("Depth", "value (m)"), ("Temperature", "value (°C)")):
        (folder / f"{sensor}.csv").write_text(
            f"image,timestamp,{fields}\n"
            "./SubPipe/DATA/Chunk2/Cam0_images/1000.000.jpg,1000.0003,16.2\n"
            "./SubPipe/DATA/Chunk2/Cam0_images/1000.033.jpg,1000.0336,16.3\n",
            encoding="utf-8",
        )
    records = read_telemetry([folder], tmp_path)
    depth = records[0]
    assert depth["time_basis"] == CAMERA_ALIGNED_EXPORT
    assert depth["source_chunks"] == ["Chunk2"]
    match = match_telemetry(depth, 1000., .30, "1000.000")
    assert match["method"] == "image_key"
    assert match["dt_s"] == pytest.approx(.0003)
    assert match["time_basis"] == CAMERA_ALIGNED_EXPORT
    rows = {row["name"]: row for row in environment_profile(records)}
    assert rows["auv_depth"]["source_provenance"] == "DERIVED"
    assert rows["auv_depth"]["source_time_method"].endswith("pdf#page=3")
    assert rows["Temperature.value"]["unit"] == "°C"
    assert rows["Temperature.value"]["source_provenance"] == "DERIVED"
    assert rows["water_temperature"]["provenance"] == "UNAVAILABLE"
    budget = next(row for row in message_budget([], records, symbol_rate=2000, k=1024) if row["priority"] == "P0")
    assert budget["cadence_s"] == pytest.approx(.0333)
    assert budget["cadence_basis"] == CAMERA_ALIGNED_EXPORT
    assert budget["native_sensor_cadence_s"] is None
    assert budget["native_sensor_cadence_provenance"] == "UNAVAILABLE"
