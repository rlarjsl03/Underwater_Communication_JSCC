"""Conservative inventory adapter for the MATLAB-only Watermark benchmark."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import h5py
from scipy.io import whosmat

from analysis.provenance import ValueOrigin, jsonable


OFFICIAL_URL = "https://www.ffi.no/en/research/watermark"


def _mat_manifest(path: Path) -> dict[str, Any]:
    try:
        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as handle:
                variables = [
                    {
                        "name": str(name),
                        "shape": list(value.shape) if hasattr(value, "shape") else None,
                        "dtype": str(value.dtype) if hasattr(value, "dtype") else "group",
                    }
                    for name, value in handle.items()
                ]
            flavor = "MATLAB_v7.3_HDF5"
        else:
            variables = [
                {"name": name, "shape": list(shape), "dtype": dtype}
                for name, shape, dtype in whosmat(path)
            ]
            flavor = "MAT_v5_or_earlier"
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "mat_flavor": flavor,
            "variables": variables,
            "readable": True,
        }
    except (OSError, ValueError, NotImplementedError) as exc:
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "readable": False,
            "error": str(exc),
        }


def inspect_watermark(root: str | Path, maximum_manifests: int = 100) -> dict[str, Any]:
    base = Path(root).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Watermark directory does not exist: {base}")
    mat_files = sorted(base.rglob("*.mat"))
    matlab_files = sorted(base.rglob("*.m"))
    manifests = [_mat_manifest(path) for path in mat_files[:maximum_manifests]]
    return jsonable(
        {
            "dataset": "Watermark V1",
            "root": str(base),
            "official_url": OFFICIAL_URL,
            "mat_file_count": len(mat_files),
            "matlab_source_file_count": len(matlab_files),
            "manifests": manifests,
            "manifest_truncated": len(mat_files) > len(manifests),
            "matlab_engine_for_python_installed": find_spec("matlab.engine") is not None,
            "support_level": "inventory_and_input_validation_only",
            "replay_status": "not_implemented_in_python",
            "origin": ValueOrigin.METADATA.value if mat_files else ValueOrigin.UNAVAILABLE.value,
            "limitations": (
                "Watermark wraps FFI Mime and is distributed as MATLAB software. This adapter does "
                "not claim a Python reimplementation. Run the official MATLAB benchmark separately, "
                "then import its exported metrics for cross-validation."
            ),
        }
    )

