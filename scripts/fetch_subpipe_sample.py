"""Fetch a size-capped temporal sample from the official SubPipeMini ZIP."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import threading
import time
from urllib.request import Request, urlopen
import zipfile
import zlib


ARCHIVE = "https://zenodo.org/record/12666132/files/SubPipeMini.zip"
SENSORS = {"depth.csv", "altitude.csv", "estimatedstate.csv", "temperature.csv",
           "watervelocity.csv", "pressure.csv"}


class RangeZip(io.RawIOBase):
    def __init__(self, budget: int, url: str = ARCHIVE):
        self.position = 0
        self.size = None
        self.budget = budget
        self.url = url
        self.requested = 0
        self.lock = threading.Lock()
        self.tail = self.fetch(None, 131072)

    def fetch(self, start: int | None, length: int) -> bytes:
        if length <= 0:
            return b""
        end = length if start is None else start + length - 1
        span = f"-{length}" if start is None else f"{start}-{end}"
        last_error = None
        for attempt in range(4):
            with self.lock:
                if self.requested + length > self.budget:
                    raise OSError("Byte range request budget exhausted")
                self.requested += length
            urls = (f"{self.url}?sample_range={span}", self.url,
                    f"{self.url.replace('/record/', '/records/')}?download=1&sample_range={span}")
            url = urls[attempt % len(urls)]
            request = Request(url, headers={"Range": f"bytes={span}", "Accept": "*/*",
                                          "User-Agent": "Underwater JSCC study"})
            try:
                with urlopen(request, timeout=16) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or match is None:
                        raise OSError("Server did not honor the byte range")
                    first, last, size = map(int, match.groups())
                    if first != (size - length if start is None else start) or last - first + 1 != length:
                        raise OSError("Unexpected Content-Range")
                    if self.size is not None and self.size != size:
                        raise OSError("Archive length changed")
                    self.size = size
                    data = response.read(length + 1)
                    if len(data) != length:
                        raise OSError("Incomplete byte range")
                    return data
            except OSError as exc:
                last_error = exc
                time.sleep(0.4 * (attempt + 1))
        raise OSError(f"Cannot read archive range {span}: {last_error}")

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, origin + offset)
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        length = remaining if size < 0 else min(remaining, size)
        tail_start = self.size - len(self.tail)
        if self.position >= tail_start:
            start = self.position - tail_start
            data = self.tail[start:start + length]
        else:
            data = self.fetch(self.position, length)
        self.position += len(data)
        return data

    def member(self, info, end):
        span = end - info.header_offset
        if not 30 <= span <= info.compress_size + 139264:
            raise ValueError(f"Unexpected ZIP entry bounds: {info.filename}")
        block = self.fetch(info.header_offset, span)
        if block[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid local header: {info.filename}")
        name_size, extra_size = struct.unpack_from("<HH", block, 26)
        offset = 30 + name_size + extra_size
        name = block[30:30 + name_size].decode("utf-8" if info.flag_bits & 2048 else "cp437")
        if name != info.filename:
            raise ValueError(f"Central and local headers disagree: {info.filename}")
        payload = block[offset:offset + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(payload, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"Unsupported ZIP compression: {info.compress_type}")
        if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
            raise ValueError(f"CRC or length mismatch: {info.filename}")
        return payload


def catalog(archive):
    images = defaultdict(dict)
    masks = defaultdict(dict)
    sensors = []
    extras = []
    for info in archive.infolist():
        item = PurePosixPath(info.filename)
        parts = item.parts
        if item.is_absolute() or ".." in parts or info.is_dir():
            continue
        chunk = next((p for p in parts if re.fullmatch(r"Chunk\d+", p, re.I)), None)
        if chunk is None and parts[:2] == ("SubPipeMini", "DATA") and len(parts) >= 3:
            chunk = "DATA"
        if chunk is None:
            if item.name.lower() in {"config.yaml", "readme.md", "license"}:
                extras.append(info)
            continue
        if item.parent.name.casefold() == "cam0_images" and item.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            images[chunk][item.stem] = info
        if item.parent.name.casefold() == "segmentation" and item.stem.endswith("_label") and item.suffix.lower() == ".png":
            masks[chunk][item.stem.removesuffix("_label")] = info
        if item.name.lower() in SENSORS:
            sensors.append(info)
    return images, masks, sensors, extras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/SubPipe-sample"))
    parser.add_argument("--pairs-per-chunk", type=int, default=24)
    parser.add_argument("--max-mib", type=int, default=240)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_mib <= 512 or args.pairs_per_chunk < 1 or not 1 <= args.workers <= 12:
        parser.error("Use a budget of 1–512 MiB, at least one pair, and 1–12 workers")
    remote = RangeZip(args.max_mib * (1 << 20))
    with zipfile.ZipFile(remote) as archive:
        images, masks, sensors, extras = catalog(archive)
        all_entries = sorted(archive.infolist(), key=lambda f: f.header_offset)
        ends = {item.header_offset: nxt.header_offset for item, nxt in zip(all_entries, all_entries[1:])}
        ends[all_entries[-1].header_offset] = archive.start_dir
    available = {}
    selected = []
    time_blocks = None
    for chunk in sorted(images.keys() | masks.keys()):
        keys = sorted(images[chunk].keys() & masks[chunk].keys())
        raw_names = sorted(images[chunk])
        gaps = sorted(float(b) - float(a) for a, b in zip(raw_names, raw_names[1:]))
        available[chunk] = {
            "camera_entries": len(raw_names), "label_entries": len(masks[chunk]), "paired_entries": len(keys),
            "camera_example": raw_names[:2], "mask_example": sorted(masks[chunk])[:2],
            "cam0_span_s": float(raw_names[-1]) - float(raw_names[0]) if raw_names else None,
            "cam0_median_gap_s": gaps[len(gaps) // 2] if gaps else None,
        }
        groups = [keys]
        if chunk == "DATA" and keys:
            begin, end = float(keys[0]), float(keys[-1])
            if end <= begin:
                raise ValueError("Flat SubPipeMini requires distinct timestamps")
            boundaries = [begin + (end - begin) * i / 5 for i in range(6)]
            groups = [[] for _ in range(5)]
            for key in keys:
                index = min(4, int(5 * (float(key) - begin) / (end - begin)))
                groups[index].append(key)
            time_blocks = {"boundaries_s": boundaries, "paired_counts": [len(g) for g in groups]}
        for group in groups:
            count = min(args.pairs_per_chunk, len(group))
            for index in range(count):
                key = group[(2 * index + 1) * len(group) // (2 * count)]
                selected.extend((images[chunk][key], masks[chunk][key]))
    print(json.dumps({"archive_bytes": remote.size, "chunks": available, "time_blocks": time_blocks,
                      "sensors": [i.filename for i in sensors]}, indent=2), flush=True)
    if not selected:
        raise ValueError("Archive has no matching Cam0 RGB and label stems")
    if args.list:
        return
    selected.extend(sensors + extras)
    span_total = sum(ends[i.header_offset] - i.header_offset for i in selected)
    if span_total + remote.requested > remote.budget:
        raise ValueError(f"Selected members require {span_total} bytes plus ZIP index. Lower --pairs-per-chunk.")
    args.out.mkdir(parents=True, exist_ok=True)

    def save(info):
        destination = args.out.joinpath(*PurePosixPath(info.filename).parts)
        if destination.exists():
            data = destination.read_bytes()
            if len(data) == info.file_size and zlib.crc32(data) == info.CRC:
                return {"file": info.filename, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        data = remote.member(info, ends[info.header_offset])
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".part")
        temp.write_bytes(data)
        temp.replace(destination)
        return {"file": info.filename, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    print(f"Fetching {len(selected)} members ({span_total:,} range bytes excluding index/retries)", flush=True)
    files, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(save, info): info.filename for info in selected}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                files.append(future.result())
            except (OSError, ValueError) as exc:
                failed.append({"file": futures[future], "error": str(exc)})
            if index % 40 == 0:
                print(f"Processed {index}/{len(selected)} members, {len(failed)} still unavailable", flush=True)
    manifest = {"source": ARCHIVE, "doi": "10.5281/zenodo.12666132", "archive_bytes": remote.size,
                "range_bytes_requested_this_run": remote.requested, "size_cap_bytes": remote.budget,
                "pairs_per_chunk_requested": args.pairs_per_chunk, "chunks_in_archive": available,
                "time_blocks": time_blocks,
                "sampling": "midpoints of equal-count bins in each original Chunk or controlled time block",
                "files": sorted(files, key=lambda row: row["file"]), "failed": failed}
    (args.out / "sample_acquisition.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified {len(files)} members by ZIP CRC and recorded SHA-256 at {args.out}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} members unavailable. Re-run the same command to retry.")


if __name__ == "__main__":
    main()
