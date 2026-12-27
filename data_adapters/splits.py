"""Chunk-group split and cross-split leakage checks for camera frames."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from itertools import combinations
import re


def assign_splits(rows, val_groups=None, test_groups=None, gap_s=5.0):
    """Update paired rows in place with deterministic group and exclusion labels."""
    if gap_s < 0:
        raise ValueError("split gap must be nonnegative")
    paired = [row for row in rows if row["label"]]
    groups = sorted({row["group"] for row in paired},
                    key=lambda value: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", value)])
    if len(groups) < 3:
        for row in paired:
            row.update(split="excluded", exclude_reason="fewer_than_three_labelled_groups")
        return {"status": "NOT_AVAILABLE", "reason": "at least three labelled groups are required",
                "gap_s": gap_s, "groups": groups}
    test_groups = set(groups[-1:] if test_groups is None else test_groups)
    val_groups = set(groups[-2:-1] if val_groups is None else val_groups)
    if not val_groups or not test_groups or val_groups & test_groups or (val_groups | test_groups) - set(groups):
        raise ValueError("train/val/test groups must exist and be mutually exclusive")
    split_groups = {"test": test_groups, "val": val_groups, "train": set(groups) - test_groups - val_groups}
    clocks = []
    hashes = set()
    for split, members in split_groups.items():
        current = [row for row in paired if row["group"] in members]
        accepted_times = []
        accepted_hashes = set()
        for row in current:
            time_s = row["timestamp_s"]
            insertion = bisect_left(clocks, time_s) if time_s is not None else 0
            neighbors = clocks[max(0, insertion - 1):insertion + 1]
            exact = bool({row["image_sha256"], row["image_pixels_sha256"]} & hashes)
            near = time_s is not None and any(abs(time_s - t) <= gap_s for t in neighbors)
            if exact or near:
                reason = "cross_split_duplicate_image" if exact else "cross_split_time_boundary"
                row.update(split="excluded", exclude_reason=reason)
                continue
            row.update(split=split, exclude_reason="")
            if time_s is not None:
                accepted_times.append(time_s)
            accepted_hashes.update([row["image_sha256"], row["image_pixels_sha256"]])
        clocks = sorted(clocks + accepted_times)
        hashes.update(accepted_hashes)
    counts = defaultdict(int)
    for row in paired:
        counts[row["split"]] += 1
    return {"status": "READY" if all(counts.get(s) for s in split_groups) else "NOT_AVAILABLE",
            "groups": {split: sorted(members) for split, members in split_groups.items()},
            "counts": dict(counts), "gap_s": gap_s,
            "leakage_check": "SHA-256 file and decoded RGB pixel hashes, and shared-clock frame separation",
            "exclusion_priority": "test, then validation, then training"}


def split_leakage_report(rows, gap_s):
    """Report the remaining cross-split separation and duplicate checks."""
    splits = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
    checks = []
    for (left, a), (right, b) in combinations(splits.items(), 2):
        clocks = sorted(row["timestamp_s"] for row in b if row["timestamp_s"] is not None)
        nearest = []
        for row in a:
            time_s = row["timestamp_s"]
            if time_s is None or not clocks:
                continue
            at = bisect_left(clocks, time_s)
            nearest.append(min(abs(time_s - neighbor) for neighbor in clocks[max(0, at - 1):at + 1]))
        min_gap = min(nearest) if nearest else None
        shared_groups = {row["group"] for row in a} & {row["group"] for row in b}
        hash_counts = {key: len({row[key] for row in a} & {row[key] for row in b})
                       for key in ("image_sha256", "image_pixels_sha256")}
        passes = not shared_groups and not any(hash_counts.values()) and (min_gap is None or min_gap > gap_s)
        status = "UNAVAILABLE"
        if a and b:
            if not passes:
                status = "FAIL"
            elif len(nearest) == len(a) and all(row["timestamp_s"] is not None for row in b):
                status = "PASS"
        checks.append({"left": left, "right": right, "left_images": len(a), "right_images": len(b),
                       "common_groups": len(shared_groups), "duplicate_file_hashes": hash_counts["image_sha256"],
                       "duplicate_rgb_pixel_hashes": hash_counts["image_pixels_sha256"],
                       "closest_timestamp_gap_s": min_gap, "required_gap_s": gap_s,
                       "status": status})
    return checks
