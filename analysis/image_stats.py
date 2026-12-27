"""Image, segmentation-label, duplicate and JSCC-budget statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

from analysis.provenance import ParameterRecord, ValueOrigin, jsonable


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def discover_images(root: str | Path, *, name_suffix: str | None = None) -> list[Path]:
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory does not exist: {directory}")
    paths = [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and (name_suffix is None or path.stem.endswith(name_suffix))
    ]
    return sorted(paths)


def _chunk_id(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    for part in relative.parts[:-1]:
        if re.fullmatch(r"(?i)(chunk|mission|sequence)[_-]?\d+", part):
            return part
    return relative.parts[0] if len(relative.parts) > 1 else "ungrouped"


def _dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        values = np.asarray(gray)
    bits = values[:, 1:] > values[:, :-1]
    output = 0
    for bit in bits.reshape(-1):
        output = (output << 1) | int(bit)
    return output


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def image_inventory(paths: Sequence[Path], root: Path) -> dict[str, Any]:
    resolutions: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    channels: Counter[str] = Counter()
    failures: list[dict[str, str]] = []
    chunks: Counter[str] = Counter()
    for path in paths:
        chunks[_chunk_id(path, root)] += 1
        try:
            with Image.open(path) as image:
                resolutions[f"{image.width}x{image.height}"] += 1
                formats[(image.format or path.suffix.lstrip(".")).upper()] += 1
                channels[image.mode] += 1
                image.verify()
        except (OSError, ValueError) as exc:
            failures.append({"path": str(path), "error": str(exc)})
    return {
        "image_count": len(paths),
        "resolution_counts": dict(resolutions),
        "format_counts": dict(formats),
        "mode_counts": dict(channels),
        "chunk_or_mission_counts": dict(chunks),
        "read_failures": failures,
    }


def duplicate_and_similarity_stats(
    paths: Sequence[Path],
    root: Path,
    *,
    maximum_images: int = 5000,
    near_duplicate_similarity: float = 0.95,
) -> dict[str, Any]:
    if maximum_images < 2 or not 0 < near_duplicate_similarity <= 1:
        raise ValueError("invalid duplicate-analysis settings")
    selected = list(paths[:maximum_images])
    sha_groups: dict[str, list[str]] = defaultdict(list)
    hashes: dict[Path, int] = {}
    failures: list[str] = []
    for path in selected:
        try:
            sha_groups[_file_sha256(path)].append(str(path.relative_to(root)))
            hashes[path] = _dhash(path)
        except (OSError, ValueError):
            failures.append(str(path))
    exact_groups = [items for items in sha_groups.values() if len(items) > 1]
    consecutive: list[dict[str, Any]] = []
    by_chunk: dict[str, list[Path]] = defaultdict(list)
    for path in selected:
        if path in hashes:
            by_chunk[_chunk_id(path, root)].append(path)
    for chunk, group in by_chunk.items():
        group.sort()
        for first, second in zip(group, group[1:]):
            distance = (hashes[first] ^ hashes[second]).bit_count()
            similarity = 1.0 - distance / 64.0
            if similarity >= near_duplicate_similarity:
                consecutive.append(
                    {
                        "chunk": chunk,
                        "first": str(first.relative_to(root)),
                        "second": str(second.relative_to(root)),
                        "dhash_similarity": similarity,
                    }
                )
    return {
        "analyzed_count": len(selected),
        "truncated": len(paths) > len(selected),
        "exact_duplicate_group_count": len(exact_groups),
        "exact_duplicate_extra_file_count": sum(len(group) - 1 for group in exact_groups),
        "exact_duplicate_groups": exact_groups[:100],
        "near_duplicate_definition": "consecutive frames within the same chunk, 64-bit dHash similarity",
        "near_duplicate_threshold": near_duplicate_similarity,
        "near_duplicate_pair_count": len(consecutive),
        "near_duplicate_pairs": consecutive[:200],
        "failures": failures,
    }


def _label_key_array(image: Image.Image) -> tuple[np.ndarray, str]:
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.int64), "class_id"
    if array.ndim == 3 and array.shape[2] >= 3:
        rgb = array[..., :3].astype(np.int64)
        encoded = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        return encoded, "rgb24"
    raise ValueError(f"unsupported mask shape {array.shape}")


def _normalize_pipeline_label(value: int | Sequence[int] | None, encoding: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError("RGB pipeline label must have exactly three values")
        red, green, blue = (int(item) for item in value)
        if min(red, green, blue) < 0 or max(red, green, blue) > 255:
            raise ValueError("RGB label entries must lie in [0,255]")
        return (red << 16) | (green << 8) | blue
    return int(value)


def label_distribution(
    mask_paths: Sequence[Path],
    *,
    pipeline_label: int | Sequence[int] | None = None,
    maximum_masks: int = 2000,
) -> dict[str, Any]:
    counts: Counter[int] = Counter()
    failures: list[dict[str, str]] = []
    encoding: str | None = None
    analyzed = list(mask_paths[:maximum_masks])
    for path in analyzed:
        try:
            with Image.open(path) as image:
                keys, current_encoding = _label_key_array(image)
            if encoding is None:
                encoding = current_encoding
            elif encoding != current_encoding:
                raise ValueError(f"mixed mask encodings: {encoding} and {current_encoding}")
            unique, frequency = np.unique(keys, return_counts=True)
            counts.update({int(key): int(count) for key, count in zip(unique, frequency)})
        except (OSError, ValueError) as exc:
            failures.append({"path": str(path), "error": str(exc)})
    total = sum(counts.values())
    encoding = encoding or "unknown"
    label = _normalize_pipeline_label(pipeline_label, encoding)
    rows: list[dict[str, Any]] = []
    for key, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        display = (
            f"#{(key >> 16) & 255:02X}{(key >> 8) & 255:02X}{key & 255:02X}"
            if encoding == "rgb24"
            else str(key)
        )
        rows.append(
            {
                "encoded_label": key,
                "display_label": display,
                "pixel_count": count,
                "proportion": count / total if total else None,
            }
        )
    return {
        "mask_count_discovered": len(mask_paths),
        "mask_count_analyzed": len(analyzed),
        "truncated": len(mask_paths) > len(analyzed),
        "encoding": encoding,
        "class_count": len(counts),
        "classes": rows,
        "pipeline_label_configured": label,
        "pipeline_region_proportion": counts.get(label, 0) / total if total and label is not None else None,
        "pipeline_origin": "user_configured_label" if label is not None else "unavailable",
        "failures": failures,
    }


def jscc_source_requirements(
    inventory: dict[str, Any],
    *,
    network_input_size: tuple[int, int] = (128, 128),
    channel_uses: Sequence[int] = (1024, 2048, 4096),
    symbol_rate: float = 2000.0,
) -> dict[str, Any]:
    if min(network_input_size) <= 0 or symbol_rate <= 0 or any(item <= 0 for item in channel_uses):
        raise ValueError("input size, symbol rate and channel uses must be positive")
    source_values = network_input_size[0] * network_input_size[1] * 3
    budgets = []
    for uses in channel_uses:
        budgets.append(
            {
                "complex_channel_uses": int(uses),
                "complex_uses_per_rgb_value": uses / source_values,
                "real_channel_dimensions_per_rgb_value": 2 * uses / source_values,
                "packet_duration_s_without_overhead": uses / symbol_rate,
            }
        )
    return {
        "observed_resolution_counts": inventory["resolution_counts"],
        "network_input_resolution": list(network_input_size),
        "resize_or_crop_required": any(
            key != f"{network_input_size[0]}x{network_input_size[1]}"
            for key in inventory["resolution_counts"]
        ),
        "rgb_source_values_per_network_input": source_values,
        "symbol_rate_symbols_per_s": symbol_rate,
        "budgets": budgets,
        "warning": (
            "Channel uses count complex latent symbols; it is not acoustic bandwidth in Hz. "
            "Packet durations omit pilots, guards, pulse-shaping transients and synchronization."
        ),
    }


def analyze_image_collection(
    image_root: str | Path,
    image_paths: Sequence[Path],
    *,
    mask_paths: Sequence[Path] = (),
    pipeline_label: int | Sequence[int] | None = None,
    dataset_name: str,
    official_test_data: bool = False,
    network_input_size: tuple[int, int] = (128, 128),
    channel_uses: Sequence[int] = (1024, 2048, 4096),
    symbol_rate: float = 2000.0,
) -> dict[str, Any]:
    root = Path(image_root).resolve()
    inventory = image_inventory(image_paths, root)
    duplicates = duplicate_and_similarity_stats(image_paths, root) if image_paths else {
        "analyzed_count": 0,
        "exact_duplicate_group_count": 0,
        "near_duplicate_pair_count": 0,
    }
    labels = label_distribution(mask_paths, pipeline_label=pipeline_label) if mask_paths else {
        "mask_count_discovered": 0,
        "mask_count_analyzed": 0,
        "class_count": 0,
        "classes": [],
        "pipeline_region_proportion": None,
        "pipeline_origin": "unavailable",
    }
    requirements = jscc_source_requirements(
        inventory,
        network_input_size=network_input_size,
        channel_uses=channel_uses,
        symbol_rate=symbol_rate,
    )
    return jsonable(
        {
            "dataset": dataset_name,
            "root": str(root),
            "actual_local_data_analyzed": bool(image_paths),
            "official_test_data": official_test_data,
            "training_allowed": not official_test_data,
            "inventory": inventory,
            "labels": labels,
            "duplicates_and_frame_similarity": duplicates,
            "jscc_source_requirements": requirements,
            "split_policy": (
                "Split by Chunk/Mission/Sequence before frame sampling. Consecutive frames from one "
                "group must not cross train/test boundaries."
            ),
        }
    )


def image_parameter_records(result: dict[str, Any]) -> list[dict[str, Any]]:
    source = result["root"]
    inventory = result["inventory"]
    labels = result["labels"]
    records = [
        ParameterRecord(
            "Image Resolution",
            inventory["resolution_counts"],
            "pixels (width x height)",
            ValueOrigin.MEASURED_CALCULATED,
            "high",
            source,
            "PIL header inspection for every discovered image.",
        ),
        ParameterRecord(
            "Image Count",
            inventory["image_count"],
            "images",
            ValueOrigin.MEASURED_CALCULATED,
            "high",
            source,
        ),
        ParameterRecord(
            "Pipeline Region Proportion",
            labels.get("pipeline_region_proportion"),
            "fraction of mask pixels",
            (
                ValueOrigin.MEASURED_CALCULATED
                if labels.get("pipeline_region_proportion") is not None
                else ValueOrigin.UNAVAILABLE
            ),
            "high" if labels.get("pipeline_region_proportion") is not None else "low",
            source,
            "Pixel count for explicitly configured pipeline class.",
            (
                "No official class-to-color mapping was available; configure a pipeline label."
                if labels.get("pipeline_region_proportion") is None else ""
            ),
        ),
        ParameterRecord(
            "Semantic Importance",
            None,
            "task-dependent",
            ValueOrigin.UNAVAILABLE,
            "high",
            source,
            limitations=(
                "Semantic importance and task loss belong to the team-B semantic encoder/task head; "
                "no surrogate semantic result is generated."
            ),
        ),
    ]
    return [record.to_dict() for record in records]

