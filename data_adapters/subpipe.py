"""SubPipe/SubPipeMini RGB and semantic-segmentation adapter."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

from analysis.image_stats import IMAGE_EXTENSIONS, analyze_image_collection


OFFICIAL_URL = "https://github.com/remaro-network/SubPipe-dataset"
ZENODO_URL = "https://zenodo.org/records/12666132"


def discover_subpipe(root: str | Path) -> dict[str, Any]:
    base = Path(root).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"SubPipe root does not exist: {base}")
    chunks = sorted(
        path for path in base.rglob("*") if path.is_dir() and re.fullmatch(r"(?i)Chunk\d+", path.name)
    )
    images: list[Path] = []
    masks: list[Path] = []
    segmentation_renderings: list[Path] = []
    for chunk in chunks:
        camera = chunk / "Cam0_images"
        if camera.is_dir():
            images.extend(
                path for path in camera.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        segmentation = chunk / "Segmentation"
        if segmentation.is_dir():
            for path in segmentation.iterdir():
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if path.stem.endswith("_label"):
                    masks.append(path)
                else:
                    segmentation_renderings.append(path)
    return {
        "root": base,
        "chunks": chunks,
        "images": sorted(images),
        "masks": sorted(masks),
        "segmentation_renderings": sorted(segmentation_renderings),
    }


def analyze_subpipe(
    root: str | Path,
    *,
    pipeline_label: int | Sequence[int] | None = None,
    symbol_rate: float = 2000.0,
) -> dict[str, Any]:
    found = discover_subpipe(root)
    result = analyze_image_collection(
        found["root"],
        found["images"],
        mask_paths=found["masks"],
        pipeline_label=pipeline_label,
        dataset_name="SubPipe/SubPipeMini",
        symbol_rate=symbol_rate,
    )
    result["adapter"] = {
        "official_url": OFFICIAL_URL,
        "zenodo_url": ZENODO_URL,
        "chunk_count": len(found["chunks"]),
        "segmentation_rendering_count": len(found["segmentation_renderings"]),
        "expected_structure": "DATA/ChunkN/Cam0_images and DATA/ChunkN/Segmentation/*_label.png",
        "official_camera_resolution": [2704, 1520],
        "official_camera_resolution_origin": "metadata_only; local inventory is reported separately",
        "warning": (
            "SubPipe is an image/robotics observation dataset, not an acoustic communication channel."
        ),
    }
    if not found["images"]:
        result["inventory"]["read_failures"].append(
            {"path": str(found["root"]), "error": "no Cam0_images files discovered"}
        )
    return result

