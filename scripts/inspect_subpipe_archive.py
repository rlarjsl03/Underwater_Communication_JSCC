"""Inspect official SubPipe ZIP indexes with capped range reads and no extraction."""

import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path, PurePosixPath
from statistics import median
import zipfile

import _bootstrap  # noqa: F401
from data_adapters.subpipe_segmentation import json_file, write_csv
from scripts.fetch_subpipe_sample import ARCHIVE, RangeZip, catalog


ARCHIVES = {"mini": ARCHIVE, "full": ARCHIVE.replace("SubPipeMini.zip", "SubPipe.zip")}


def describe_archive(archive):
    images, masks, sensors, _ = catalog(archive)
    findings, unmatched = [], []
    for chunk in sorted(images.keys() | masks.keys()):
        camera, labels = images[chunk], masks[chunk]
        paired = sorted(camera.keys() & labels.keys())
        timestamps = sorted((round(float(stem) * 1000), stem) for stem in camera)
        clocks = [clock for clock, _ in timestamps]
        gaps_ms = [right - left for left, right in zip(clocks, clocks[1:])]
        span_s = (clocks[-1] - clocks[0]) / 1000 if len(clocks) > 1 else None
        camera_bytes = sum(item.file_size for item in camera.values())
        pair_registry = [(key, camera[key].file_size, camera[key].CRC, labels[key].file_size, labels[key].CRC)
                         for key in paired]
        files = [item.filename for item in sensors if chunk in PurePosixPath(item.filename).parts]
        findings.append({
            "archive_group": chunk, "cam0_count": len(camera), "pipeline_label_count": len(labels),
            "exact_stem_pair_count": len(paired), "label_without_exact_cam0": len(labels) - len(paired),
            "cam0_first_timestamp": timestamps[0][1] if timestamps else None,
            "cam0_last_timestamp": timestamps[-1][1] if timestamps else None,
            "cam0_span_s": span_s, "cam0_median_interval_ms": median(gaps_ms) if gaps_ms else None,
            "cam0_file_bytes_total": camera_bytes,
            "cam0_file_bytes_per_s_over_archive_span": camera_bytes / span_s if span_s else None,
            "exact_pair_registry_sha256": hashlib.sha256(json.dumps(pair_registry).encode()).hexdigest() if paired else None,
            "telemetry_entries": files, "provenance": "DATASET_METADATA",
        })
        for stem in sorted(labels.keys() - camera.keys()):
            ms = round(float(stem) * 1000)
            position = bisect_left(clocks, ms)
            neighbors = timestamps[max(0, position - 1):position + 1]
            nearest_clock, nearest_stem = min(neighbors, key=lambda item: abs(item[0] - ms)) if neighbors else (None, None)
            unmatched.append({"archive_group": chunk, "label": labels[stem].filename,
                              "nearest_cam0": camera[nearest_stem].filename if nearest_stem else None,
                              "signed_delta_ms": nearest_clock - ms if nearest_clock is not None else None,
                              "pairing_status": "IDENTITY_UNVERIFIED", "provenance": "DATASET_METADATA"})
    return findings, unmatched


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", choices=ARCHIVES, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--max-mib", type=int, default=64)
    args = cli.parse_args()
    if not 4 <= args.max_mib <= 64:
        cli.error("Index probing is capped at 64 MiB")
    url = ARCHIVES[args.archive]
    try:
        remote = RangeZip(args.max_mib << 20, url)
        with zipfile.ZipFile(remote) as archive:
            rows, unmatched = describe_archive(archive)
            if not rows:
                raise ValueError("no Cam0 or segmentation directories found in the ZIP index")
            info = {"doi": "10.5281/zenodo.12666132", "dataset_version": "3.0.1", "source_url": url,
                    "provenance": "DATASET_METADATA", "archive_bytes": remote.size,
                    "archive_entry_count": len(archive.infolist()), "range_bytes_requested": remote.requested,
                    "zip_members_extracted": 0, "chunks": rows}
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        cli.exit(2, f"Archive index unavailable: {error}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    json_file(args.out / f"archive_{args.archive}.json", info)
    write_csv(args.out / f"archive_{args.archive}_coverage.csv",
              [{**row, "telemetry_entries": " | ".join(row["telemetry_entries"])} for row in rows])
    write_csv(args.out / f"archive_{args.archive}_unmatched_labels.csv", unmatched,
              ["archive_group", "label", "nearest_cam0", "signed_delta_ms", "pairing_status", "provenance"])
    print(f"{args.archive}: {len(rows)} indexed groups, {sum(row['cam0_count'] for row in rows)} Cam0 entries, "
          f"{sum(row['exact_stem_pair_count'] for row in rows)} exact RGB–label stems")


if __name__ == "__main__":
    main()
