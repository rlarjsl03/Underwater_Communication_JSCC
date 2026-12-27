"""SubPipe pair inventory, explicit label mapping and grouped datasets."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from analysis.environment import environment_profile
from analysis.message_budget import message_budget
from data_adapters.metadata import SOURCES, describe, export_cadence, match_telemetry, read_telemetry, timestamp_seconds
from data_adapters.splits import assign_splits, split_leakage_report


EXTENSIONS = {".jpg", ".jpeg", ".png"}
IGNORE = 255


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_csv(path, values, columns=None):
    columns = columns or list(dict.fromkeys(key for value in values for key in value))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)


def json_file(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_mask_image(image):
    values = np.asarray(image)
    if image.mode == "RGB":
        rgb = values.astype(np.uint32)
        values = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    if values.ndim != 2 or values.dtype.kind not in "biu":
        raise ValueError(f"expected indexed, RGB, or integer grayscale PNG mask, got mode={image.mode}")
    return values


def remap_mask(values, code_to_class):
    target = np.full(values.shape, IGNORE, dtype=np.uint8)
    present = set(map(int, np.unique(values)))
    unknown = present - code_to_class.keys()
    if unknown:
        raise ValueError(f"unmapped segmentation pixel code(s): {sorted(unknown)}")
    for source, encoded in code_to_class.items():
        target[values == source] = encoded
    return target


def _paths_by_stem(directory, *, mask=False):
    result = {}
    if not directory.is_dir():
        return result
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if mask and not (path.stem.endswith("_label") and path.suffix.lower() == ".png"):
            continue
        stem = path.stem.removesuffix("_label") if mask else path.stem
        if stem in result:
            raise ValueError(f"Ambiguous {'mask' if mask else 'image'} {stem} under {directory}")
        result[stem] = path
    return result


def _acquisition(root):
    path = root / "sample_acquisition.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _temporal_groups(matching, acquisition):
    times = sorted(timestamp_seconds(stem) for stem in matching if timestamp_seconds(stem) is not None)
    spec = (acquisition or {}).get("time_blocks")
    if spec:
        return spec["boundaries_s"]
    if len(times) < 2 or times[0] == times[-1]:
        return None
    return np.linspace(times[0], times[-1], 6).tolist()


def inventory(root, *, allow_time_blocks=False, telemetry_tolerance_s=.30):
    if not root.is_dir():
        raise FileNotFoundError(f"SubPipe root does not exist: {root}")
    chunks = sorted({cam.parent for cam in root.rglob("Cam0_images") if cam.is_dir()})
    if not chunks:
        raise ValueError(f"No Cam0_images found beneath {root}")
    if len({chunk.name for chunk in chunks}) != len(chunks):
        raise ValueError("Multiple identically named groups found. Audit one mission root at a time.")
    acquisition = _acquisition(root)
    telemetry = read_telemetry(chunks, root)
    by_chunk = defaultdict(list)
    for record in telemetry:
        by_chunk[record["chunk"]].append(record)
    frames, orphaned, boundaries = [], [], None
    for chunk in chunks:
        images = _paths_by_stem(chunk / "Cam0_images")
        masks = _paths_by_stem(chunk / "Segmentation", mask=True)
        flat = len(chunks) == 1 and not re.fullmatch(r"Chunk\d+", chunk.name, re.I)
        if flat and allow_time_blocks:
            boundaries = _temporal_groups(images.keys() & masks.keys(), acquisition)
        disclosed_chunks = {name for record in by_chunk[chunk.name] for name in record["source_chunks"]}
        logical_chunk = next(iter(disclosed_chunks)) if flat and len(disclosed_chunks) == 1 else chunk.name
        orphaned.extend(p.relative_to(root).as_posix() for key, p in masks.items() if key not in images)
        prior = None
        stamps = sorted(images, key=lambda key: (timestamp_seconds(key) is None, timestamp_seconds(key) or 0., key))
        for stem in stamps:
            path = images[stem]
            time_s = timestamp_seconds(stem)
            content = path.read_bytes()
            with Image.open(BytesIO(content)) as image:
                mode, (width, height) = image.mode, image.size
                pixel_hash = sha256(np.asarray(image.convert("RGB")).tobytes())
            frame_gap = time_s - prior if time_s is not None and prior is not None else None
            if time_s is not None:
                prior = time_s
            group = logical_chunk
            if boundaries and time_s is not None:
                group = f"TimeBlock{min(4, max(0, bisect_right(boundaries, time_s) - 1))}"
            has_label = stem in masks
            row = {"sample_id": f"{logical_chunk}/{stem}", "chunk": logical_chunk, "group": group,
                   "timestamp": stem if time_s is not None else "", "timestamp_s": time_s, "frame_gap_s": frame_gap,
                   "image": path.relative_to(root).as_posix(), "image_sha256": sha256(content),
                   "image_pixels_sha256": pixel_hash, "width": width, "height": height, "image_mode": mode,
                   "image_bytes": len(content), "rgb8_bytes": width * height * 3,
                   "label": "", "label_sha256": "", "label_bytes": None, "label_mode": "",
                   "raw_pixel_counts": "{}", "pipeline_ratio": None, "pipe_present": None,
                   "split": "excluded", "exclude_reason": "no_label" if not has_label else "",
                   "available_sensor_files": ";".join(record["name"] for record in by_chunk[chunk.name])}
            if has_label:
                mask = masks[stem]
                pixels = mask.read_bytes()
                with Image.open(BytesIO(pixels)) as label:
                    if label.size != (width, height):
                        raise ValueError(f"Image and label geometry differs: {path} / {mask} ({label.size})")
                    values, counts = np.unique(read_mask_image(label), return_counts=True)
                    row.update(label=mask.relative_to(root).as_posix(), label_bytes=len(pixels),
                               label_sha256=sha256(pixels), label_mode=label.mode,
                               raw_pixel_counts=json.dumps(dict(zip(values.astype(int).tolist(), counts.tolist()))))
            matches = {record["name"]: match_telemetry(record, time_s, telemetry_tolerance_s, stem)
                       for record in by_chunk[chunk.name]}
            row.update(sensor_matches=json.dumps(matches),
                       sensor_missing=";".join(name for name, value in matches.items() if value is None),
                       sensor_files_missing=";".join(sorted(SOURCES.keys() - matches.keys())),
                       sensor_fields_missing=";".join(f"{name}.{field}" for name, match in matches.items() if match
                                                       for field, value in match["values"].items() if value is None))
            frames.append(row)
    return frames, telemetry, orphaned, boundaries


def _overlay(root, row, code_to_class, path):
    with Image.open(root / row["image"]) as image, Image.open(root / row["label"]) as label:
        rgb = ImageOps.contain(image.convert("RGB"), (640, 360))
        mask = Image.fromarray(remap_mask(read_mask_image(label), code_to_class)).resize(
            rgb.size, Image.Resampling.NEAREST)
    tint = np.asarray(rgb).copy()
    pipeline = np.asarray(mask) == 1
    tint[pipeline] = np.round(.48 * tint[pipeline] + .52 * np.array([0, 235, 180])).astype(np.uint8)
    combined = Image.new("RGB", (2 * rgb.width, rgb.height))
    combined.paste(rgb, (0, 0))
    combined.paste(Image.fromarray(tint), (rgb.width, 0))
    combined.save(path)


def _telemetry_alignment(frames, telemetry, tolerance_s, synthetic):
    by_directory = defaultdict(list)
    for row in frames:
        directory = PurePosixPath(row["image"]).parent.parent
        by_directory[directory].append(json.loads(row["sensor_matches"]))
    rows = []
    for record in telemetry:
        directory = PurePosixPath(record["path"]).parent
        matches = [frame.get(record["name"]) for frame in by_directory[directory]]
        valid = [match for match in matches if match is not None]
        delta = describe([abs(match["dt_s"]) if match else None for match in matches])
        rows.append({
            "source": record["path"], "source_chunk": ", ".join(record["source_chunks"] or [record["chunk"]]),
            "sensor": record["name"], "source_time_basis": record["time_basis"],
            "method_source": record["method_source"], "provenance": "SYNTHETIC" if synthetic else "DERIVED",
            "csv_rows": len(record["all_rows"]), "valid_timestamp_rows": len(record["times"]),
            "distinct_export_timestamps": len(set(record["times"])), "export_median_interval_s": export_cadence(record),
            "native_sensor_interval_provenance": "UNAVAILABLE", "audited_frames": len(matches),
            "image_key_matches": sum(match["method"] == "image_key" for match in valid),
            "nearest_timestamp_matches": sum(match["method"] == "nearest_timestamp" for match in valid),
            "missing_matches": len(matches) - len(valid), "match_missing_rate": delta["missing_rate"],
            "median_abs_export_timestamp_delta_ms": delta["median"] * 1000 if delta["median"] is not None else None,
            "p95_abs_export_timestamp_delta_ms": delta["p95"] * 1000 if delta["p95"] is not None else None,
            "max_abs_export_timestamp_delta_ms": delta["max"] * 1000 if delta["max"] is not None else None,
            "tolerance_s": tolerance_s,
            "timestamp_delta_definition": "Camera filename timestamp versus exported CSV timestamp",
        })
    return rows


def audit_subpipe(root, destination, *, background, pipeline, ignore_codes=(), allow_time_blocks=False,
                  gap_s=5.0, tolerance_s=.30, k=1024, symbol_rate=2000., synthetic=False,
                  channel_profile=None, val_groups=None, test_groups=None):
    root, destination = Path(root).resolve(), Path(destination)
    if tolerance_s < 0:
        raise ValueError("telemetry tolerance must be nonnegative")
    code_sets = [set(background), set(pipeline), set(ignore_codes)]
    if not code_sets[0] or not code_sets[1] or sum(map(len, code_sets)) != len(set.union(*code_sets)):
        raise ValueError("Provide disjoint background, pipeline, and optional ignore codes")
    code_to_class = {code: cls for cls, codes in zip((0, 1, IGNORE), code_sets) for code in sorted(codes)}
    frames, telemetry, orphaned, boundaries = inventory(
        root, allow_time_blocks=allow_time_blocks, telemetry_tolerance_s=tolerance_s)
    histogram = Counter()
    for row in frames:
        counts = {int(code): count for code, count in json.loads(row["raw_pixel_counts"]).items()}
        histogram.update(counts)
        unknown = counts.keys() - code_to_class.keys()
        if unknown:
            raise ValueError(f"{row['label']} has unmapped integer codes {sorted(unknown)}")
        valid = sum(n for code, n in counts.items() if code_to_class[code] != IGNORE)
        positives = sum(n for code, n in counts.items() if code_to_class[code] == 1)
        row.update(pipeline_ratio=positives / valid if valid else None, pipe_present=positives > 0 if valid else None,
                   raw_pixel_ratios=json.dumps({code: n / sum(counts.values()) for code, n in counts.items()}),
                   provenance="SYNTHETIC" if synthetic else "DERIVED",
                   source_provenance="SYNTHETIC" if synthetic else "MEASURED")
    split = assign_splits(frames, val_groups=val_groups, test_groups=test_groups, gap_s=gap_s)
    split["time_block_boundaries_s"] = boundaries
    leakage = split_leakage_report(frames, gap_s)
    if any(check["status"] == "FAIL" for check in leakage):
        raise ValueError("Cross-split leakage verification failed")
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "subpipe_profile.csv", frames)
    manifest = destination / "split_manifest.csv"
    write_csv(manifest, frames, ["sample_id", "chunk", "group", "split", "exclude_reason", "timestamp_s",
                                 "image", "label", "image_sha256", "image_pixels_sha256", "label_sha256",
                                 "pipeline_ratio", "source_provenance"])
    mapping = {"raw_to_train": code_to_class, "class_names": ["background", "pipeline"],
               "pipeline_index": 1, "ignore_index": IGNORE, "observed_pixel_counts": dict(histogram),
               "encoding": "Palette/gray use the raw integer index. RGB uses the packed 0xRRGGBB integer.",
               "provenance": "SYNTHETIC" if synthetic else "DERIVED"}
    json_file(destination / "label_mapping.json", mapping)
    write_csv(destination / "environment_profile.csv", environment_profile(telemetry, channel_profile, synthetic))
    acquisition = _acquisition(root)
    write_csv(destination / "message_budget.csv", message_budget(
        frames, telemetry, symbol_rate=symbol_rate, k=k, synthetic=synthetic, acquisition=acquisition))
    alignment = _telemetry_alignment(frames, telemetry, tolerance_s, synthetic)
    if alignment:
        write_csv(destination / "telemetry_alignment.csv", alignment)
    write_csv(destination / "split_leakage_checks.csv", leakage)
    paired = [row for row in frames if row["label"]]
    example = next((row for row in paired if row["pipe_present"]), None)
    if example and not synthetic:
        _overlay(root, example, code_to_class, destination / "sample_rgb_mask_overlay.png")
    status = {"type": "SYNTHETIC_TEST" if synthetic else "SUBPIPE_RANGE_SAMPLE" if acquisition else "LOCAL_SUBPIPE",
              "root": str(root), "frames": len(frames), "labelled": len(paired), "label_histogram": dict(histogram),
              "image_bytes": describe([row["image_bytes"] for row in frames]),
              "local_image_gap_s": describe([row["frame_gap_s"] for row in frames]),
              "pipeline_ratio": describe([row["pipeline_ratio"] for row in paired]),
              "telemetry_tolerance_s": tolerance_s, "original_chunks": sorted({row["chunk"] for row in frames}),
              "split": split, "manifest_sha256": sha256(manifest.read_bytes()), "orphan_labels": orphaned,
              "split_leakage_checks": leakage, "telemetry_alignment": alignment,
              "overlay_sample": example["sample_id"] if example and not synthetic else None,
              "acquisition": {key: value for key, value in acquisition.items() if key != "files"}
              if acquisition else None,
              "telemetry": [{**{key: record[key] for key in
                                ("chunk", "path", "fields", "headers", "time_field", "source_chunks", "time_basis")},
                             "rows": len(record["all_rows"]), "timestamp_rows": len(record["times"])}
                            for record in telemetry]}
    json_file(destination / "data_audit.json", status)
    lines = ["# SubPipe dataset audit", "", f"Data scope **{status['type']}**.",
             f"Read {len(frames)} Cam0 images, {len(paired)} matching label PNGs, and {len(orphaned)} orphan labels.",
             f"Observed mask codes and counts {dict(histogram)}.",
             f"Split status **{split['status']}** with {split.get('counts', {})}.",
             f"Manifest SHA-256 `{status['manifest_sha256']}`.",
             "Telemetry alignment compares camera filenames with exported CSV rows. "
             "SubPipe camera-aligned values are interpolated from asynchronous sensor recordings.",
             "Native sensor sampling cadence and synchronization accuracy are unavailable from this export.",
             "Cross-split separation and duplicate hashes are reported in split_leakage_checks.csv.",
             "The local frame cadence reflects the input subset. Archive cadence is reported separately when available."]
    if boundaries:
        lines.extend(["", "The flat SubPipeMini acquisition is one mission. Five contiguous time blocks are "
                      "controlled groups, with a timestamp exclusion gap between splits."])
    if example and not synthetic:
        lines.extend(["", f"Overlay sample {example['sample_id']}. SubPipe is a public dataset of a submarine "
                      "outfall pipeline, property of Oceanscan-MST. Acquired by an Oceanscan-MST LAUV during "
                      "Challenge Camp 1 of H2020 REMARO."])
    (destination / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


class SubPipeSegmentation(Dataset):
    def __init__(self, root, manifest_path, mapping_path, split, *, augment=False, image_size=128):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.root = Path(root).resolve()
        with Path(manifest_path).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows or any(not row["label"] for row in self.rows):
            raise ValueError(f"manifest has no usable labelled {split} split")
        self.mapping = {int(value): int(cls) for value, cls in
                        json.loads(Path(mapping_path).read_text(encoding="utf-8"))["raw_to_train"].items()}
        self.image_size = image_size
        self.augment = augment and split == "train"
        self._cached = lru_cache(maxsize=256)(self._read)

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cached")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cached = lru_cache(maxsize=256)(self._read)

    def _read(self, index):
        row = self.rows[index]
        dimensions = (self.image_size, self.image_size)
        blobs = []
        for column in ("image", "label"):
            path = (self.root / row[column]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError(f"Manifest {column} escapes dataset root")
            blob = path.read_bytes()
            if sha256(blob) != row[f"{column}_sha256"]:
                raise ValueError(f"{column} SHA-256 changed since audit: {path}")
            blobs.append(blob)
        with Image.open(BytesIO(blobs[0])) as rgb, Image.open(BytesIO(blobs[1])) as label:
            image = np.array(rgb.convert("RGB").resize(dimensions, Image.Resampling.BILINEAR))
            if label.size != rgb.size:
                raise ValueError(f"Inconsistent image and mask geometry: {row['sample_id']}")
            # Resize indexed pixels first so class boundaries cannot introduce codes.
            mask = remap_mask(read_mask_image(label.resize(dimensions, Image.Resampling.NEAREST)), self.mapping)
        return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)

    def __getitem__(self, index):
        image, mask = self._cached(index)
        image, mask = image.float() / 255, mask.long()
        if self.augment and torch.rand(()).item() < .5:
            image, mask = image.flip(-1), mask.flip(-1)
        return {"image": image, "mask": mask, "sample_id": self.rows[index]["sample_id"]}
