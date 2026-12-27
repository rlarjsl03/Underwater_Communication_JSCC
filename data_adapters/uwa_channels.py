"""Adapter for the official Underwater Acoustic Channel Library.

The official :mod:`uwa_channels` loaders are deliberately used instead of
opening MAT files directly.  They normalize the layout differences between
MAT v5 and MATLAB v7.3/HDF5 files.  In the returned representation ``h_hat``
is always indexed as ``[time, receiver, delay]``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from importlib import metadata
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from analysis.provenance import ParameterRecord, ValueOrigin, jsonable


OFFICIAL_LIBRARY_URL = "https://github.com/uwa-channels/python"
FILE_SPEC_URL = "https://uwa-channels.github.io/docs/file_specifications/"
ZENODO_DOI = "10.5281/zenodo.21287414"


class UWAAdapterError(RuntimeError):
    """Raised when a file cannot be interpreted as an official UWA file."""


def _official_api():
    try:
        from uwa_channels import load_channel, load_noise, noisegen, replay, unpack
    except ImportError as exc:  # pragma: no cover - exercised in minimal installs
        raise UWAAdapterError(
            "The official 'uwa-channels' package is required. "
            "Install the project requirements before reading UWA MAT files."
        ) from exc
    return load_channel, load_noise, noisegen, replay, unpack


def official_library_status() -> dict[str, Any]:
    try:
        version = metadata.version("uwa-channels")
    except metadata.PackageNotFoundError:
        version = None
    return {
        "installed": version is not None,
        "version": version,
        "required_api": ["load_channel", "load_noise", "replay", "noisegen", "unpack"],
        "source": OFFICIAL_LIBRARY_URL,
    }


def _close_if_possible(value: Any) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


@contextmanager
def open_channel(path: str | Path) -> Iterator[Any]:
    load_channel, _, _, _, _ = _official_api()
    channel = load_channel(str(path))
    try:
        yield channel
    finally:
        _close_if_possible(channel)


@contextmanager
def open_noise(path: str | Path) -> Iterator[Any]:
    _, load_noise, _, _, _ = _official_api()
    noise = load_noise(str(path))
    try:
        yield noise
    finally:
        _close_if_possible(noise)


def _scalar(container: Any, key: str) -> float:
    try:
        value = np.asarray(container[key]).reshape(-1)[0]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise UWAAdapterError(f"missing or invalid scalar field {key!r}") from exc
    if np.iscomplexobj(value) or not np.isfinite(value):
        raise UWAAdapterError(f"field {key!r} must be a finite real scalar")
    return float(value)


def _shape_dtype(value: Any) -> tuple[list[int], str]:
    shape = [int(item) for item in getattr(value, "shape", np.asarray(value).shape)]
    dtype = str(getattr(value, "dtype", np.asarray(value).dtype))
    return shape, dtype


def _field_summary(container: Any, key: str) -> dict[str, Any]:
    if key not in container:
        return {"field": key, "present": False, "shape": None, "dtype": None}
    shape, dtype = _shape_dtype(container[key])
    return {"field": key, "present": True, "shape": shape, "dtype": dtype}


def _meta_summary(channel: Any) -> dict[str, Any]:
    if "meta" not in channel:
        return {}
    group = channel["meta"]
    keys = getattr(group, "keys", lambda: [])()
    result: dict[str, Any] = {}
    for key in keys:
        try:
            value = np.asarray(group[key])
            if value.size == 1 and np.issubdtype(value.dtype, np.number):
                result[str(key)] = jsonable(value.reshape(-1)[0])
            elif value.dtype == np.uint16:
                result[str(key)] = "".join(chr(int(item)) for item in value.reshape(-1) if int(item))
            else:
                result[str(key)] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        except (TypeError, ValueError, OSError):
            result[str(key)] = {"unreadable": True}
    return result


def _h_hat_complex(channel: Any, selection: slice | np.ndarray) -> np.ndarray:
    dataset = channel["h_hat"]
    dtype = getattr(dataset, "dtype", None)
    # HDF5 compound datasets must be sliced before selecting their fields; this
    # avoids forcing the full multi-hundred-MB channel into memory.
    if dtype is not None and getattr(dtype, "names", None):
        block = dataset[selection, :, :]
        if not {"real", "imag"}.issubset(block.dtype.names or ()):
            raise UWAAdapterError("h_hat compound dtype lacks real/imag fields")
        return np.asarray(block["real"] + 1j * block["imag"])
    try:
        real = np.asarray(dataset["real"])[selection, :, :]
        imag = np.asarray(dataset["imag"])[selection, :, :]
    except (KeyError, TypeError, IndexError) as exc:
        array = np.asarray(dataset)
        if not np.iscomplexobj(array):
            raise UWAAdapterError("h_hat is neither complex nor real/imag compound") from exc
        return np.asarray(array[selection, :, :])
    return np.asarray(real + 1j * imag)


def file_digest(path: str | Path, algorithm: str = "md5", chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ChannelArrays:
    h: np.ndarray
    fs_delay_hz: float
    fs_time_hz: float
    carrier_hz: float
    snapshot_indices: np.ndarray
    tracking_name: str | None
    tracking_phase_rad: np.ndarray | None
    tracking_sample_rate_hz: float | None
    tracking_stride: int
    f_resamp: np.ndarray | None
    metadata: dict[str, Any]


def inspect_channel(path: str | Path, checksum: bool = False) -> dict[str, Any]:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"UWA channel file does not exist: {source}")

    warnings: list[str] = []
    errors: list[str] = []
    with open_channel(source) as channel:
        keys = sorted(str(key) for key in channel.keys())
        required = ["h_hat", "params", "version"]
        missing = [key for key in required if key not in channel]
        if missing:
            raise UWAAdapterError(f"missing required channel fields: {', '.join(missing)}")
        fs_delay = _scalar(channel["params"], "fs_delay")
        fs_time = _scalar(channel["params"], "fs_time")
        carrier = _scalar(channel["params"], "fc")
        version = _scalar(channel, "version")
        shape, dtype = _shape_dtype(channel["h_hat"])
        if len(shape) != 3:
            raise UWAAdapterError(f"h_hat must be 3-D after loading, got {shape}")
        time_count, receiver_count, delay_count = shape
        if not all(math.isfinite(value) and value > 0 for value in (fs_delay, fs_time, carrier)):
            raise UWAAdapterError("fs_delay, fs_time and fc must be positive")
        if min(shape) <= 0 or not math.isfinite(version) or version < 1.0:
            errors.append("the official format requires nonempty CIR axes and version >= 1")
        if fs_time >= fs_delay:
            errors.append("fs_time is not slower than fs_delay; verify file axis units")
        tracking_fields = [name for name in ("phi_hat", "theta_hat") if name in channel]
        if len(tracking_fields) > 1:
            warnings.append("both phi_hat and theta_hat are present; official API gives phi_hat precedence")
        tracking = "phi_hat" if "phi_hat" in channel else (
            "theta_hat" if "theta_hat" in channel else None
        )
        if tracking:
            tracking_shape, _ = _shape_dtype(channel[tracking])
            expected = int(math.ceil(time_count * fs_delay / fs_time))
            if len(tracking_shape) != 2 or tracking_shape[1] != receiver_count:
                errors.append(
                    f"{tracking} shape {tracking_shape} does not match receiver count {receiver_count}"
                )
            elif not math.isclose(tracking_shape[0], expected, rel_tol=1e-3, abs_tol=2):
                errors.append(
                    f"{tracking} duration mismatch: {tracking_shape[0]} samples, expected about {expected}"
                )
        if "f_resamp" in channel:
            factors = np.asarray(channel["f_resamp"], dtype=float).reshape(-1)
            if factors.size not in (1, receiver_count) or not np.all(np.isfinite(factors) & (factors > 0)):
                errors.append("f_resamp must be positive and finite with one value or one per receiver")

        fields = [_field_summary(channel, name) for name in required]
        fields.extend(_field_summary(channel, name) for name in (
            "phi_hat", "theta_hat", "f_resamp", "meta"
        ))
        result = {
            "adapter": "official_uwa_channels_python",
            "official_library": official_library_status(),
            "path": str(source),
            "file_size_bytes": source.stat().st_size,
            "checksum_md5": file_digest(source) if checksum else None,
            "keys": keys,
            "fields": fields,
            "valid": not errors,
            "warnings": warnings + errors,
            "errors": errors,
            "version": version,
            "h_hat_shape_loaded": shape,
            "h_hat_dtype": dtype,
            "axis_order_loaded": ["time", "receiver", "delay"],
            "axis_order_matlab_file": ["delay", "receiver", "time"],
            "snapshot_count": time_count,
            "receiver_count": receiver_count,
            "delay_tap_count": delay_count,
            "fs_delay_hz": fs_delay,
            "fs_time_hz": fs_time,
            "carrier_hz": carrier,
            "duration_s": time_count / fs_time,
            "delay_span_s": (delay_count - 1) / fs_delay,
            "tracking_mode": tracking,
            "meta": _meta_summary(channel),
            "delay_drift_storage": (
                "removed_from_h_hat_and_encoded_in_phi_hat"
                if tracking == "phi_hat"
                else "embedded_in_h_hat" if tracking == "theta_hat" else "not_declared"
            ),
            "phase_delay_application_rule": (
                "Use official replay/unpack once. phi_hat restores phase and delay drift; "
                "theta_hat restores phase only. Never apply either twice."
            ),
            "source_specification": FILE_SPEC_URL,
        }
    return jsonable(result)


def load_channel_arrays(
    path: str | Path,
    *,
    max_snapshots: int | None = None,
    receiver_indices: Sequence[int] | None = None,
    max_tracking_samples: int = 2_000_000,
) -> ChannelArrays:
    """Load a bounded canonical subset for numerical analysis.

    ``max_snapshots`` samples the full recording uniformly rather than taking a
    contiguous prefix.  The selected indices are returned so temporal metrics
    can reject a decimated series when regular spacing is required.
    """

    with open_channel(path) as channel:
        fs_delay = _scalar(channel["params"], "fs_delay")
        fs_time = _scalar(channel["params"], "fs_time")
        carrier = _scalar(channel["params"], "fc")
        shape, _ = _shape_dtype(channel["h_hat"])
        if len(shape) != 3:
            raise UWAAdapterError("h_hat must load as [time, receiver, delay]")
        time_count, receiver_count, _ = shape
        if max_snapshots is not None and max_snapshots < 2:
            raise ValueError("max_snapshots must be None or at least two")
        if max_snapshots and time_count > max_snapshots:
            indices = np.unique(
                np.linspace(0, time_count - 1, max_snapshots, dtype=np.int64)
            )
            selection: slice | np.ndarray = indices
        else:
            indices = np.arange(time_count, dtype=np.int64)
            selection = slice(None)
        h = _h_hat_complex(channel, selection)

        if receiver_indices is not None:
            receivers = np.asarray(receiver_indices, dtype=int)
            if receivers.size == 0 or receivers.min() < 0 or receivers.max() >= receiver_count:
                raise ValueError(f"receiver indices must be in [0, {receiver_count})")
            if np.unique(receivers).size != receivers.size:
                raise ValueError("receiver indices must not contain duplicates")
            h = h[:, receivers, :]
        else:
            receivers = np.arange(receiver_count, dtype=int)

        tracking_name = "phi_hat" if "phi_hat" in channel else (
            "theta_hat" if "theta_hat" in channel else None
        )
        phase = None
        phase_stride = 1
        phase_rate = None
        if tracking_name:
            phase_count = int(channel[tracking_name].shape[0])
            if max_tracking_samples < 2:
                raise ValueError("max_tracking_samples must be at least two")
            phase_stride = max(1, math.ceil(phase_count / max_tracking_samples))
            phase = np.asarray(channel[tracking_name][::phase_stride, :])[:, receivers]
            phase_rate = fs_delay / phase_stride

        f_resamp = None
        if "f_resamp" in channel:
            raw = np.asarray(channel["f_resamp"], dtype=float).reshape(-1)
            if raw.size > 1:
                raw = raw[receivers]
            f_resamp = raw

        meta = _meta_summary(channel)

    return ChannelArrays(
        h=np.asarray(h),
        fs_delay_hz=fs_delay,
        fs_time_hz=fs_time,
        carrier_hz=carrier,
        snapshot_indices=indices,
        tracking_name=tracking_name,
        tracking_phase_rad=phase,
        tracking_sample_rate_hz=phase_rate,
        tracking_stride=phase_stride,
        f_resamp=f_resamp,
        metadata=meta,
    )


def inspect_noise(path: str | Path, checksum: bool = False) -> dict[str, Any]:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"UWA noise file does not exist: {source}")
    with open_noise(source) as noise:
        required = ["Fs", "R", "alpha", "beta", "fc", "version"]
        missing = [key for key in required if key not in noise]
        if missing:
            raise UWAAdapterError(f"missing required noise fields: {', '.join(missing)}")
        sample_rate = _scalar(noise, "Fs")
        bandwidth = _scalar(noise, "R")
        alpha = _scalar(noise, "alpha")
        carrier = _scalar(noise, "fc")
        version = _scalar(noise, "version")
        beta_shape, beta_dtype = _shape_dtype(noise["beta"])
        warnings: list[str] = []
        if not 0 < alpha <= 2:
            warnings.append("alpha must be in (0, 2]")
        if carrier - bandwidth / 2 <= 0 or carrier + bandwidth / 2 >= sample_rate / 2:
            warnings.append("noise passband does not fit strictly inside (0, Fs/2)")
        result = {
            "adapter": "official_uwa_channels_python",
            "path": str(source),
            "file_size_bytes": source.stat().st_size,
            "checksum_md5": file_digest(source) if checksum else None,
            "valid": not warnings,
            "warnings": warnings,
            "keys": sorted(str(key) for key in noise.keys()),
            "fields": [_field_summary(noise, name) for name in required],
            "sample_rate_hz": sample_rate,
            "bandwidth_hz": bandwidth,
            "bandwidth_field_note": "Noise field R is bandwidth, not channel symbol rate.",
            "alpha": alpha,
            "impulsiveness": "gaussian" if math.isclose(alpha, 2.0) else "symmetric_alpha_stable",
            "carrier_hz": carrier,
            "version": version,
            "beta_shape_stored_or_loaded": beta_shape,
            "beta_dtype": beta_dtype,
            "source_specification": FILE_SPEC_URL,
        }
    return jsonable(result)


def load_noise_beta(path: str | Path) -> tuple[np.ndarray, dict[str, float]]:
    """Return beta in documented MATLAB order ``[M, M, lag]``."""

    with open_noise(path) as noise:
        beta = np.asarray(noise["beta"], dtype=float)
        # HDF5 reverses MATLAB axes: [lag, M, M].  An open h5py file has a
        # filename attribute; the official MAT-v5 loader returns a plain dict.
        if getattr(noise, "filename", None) is not None:
            beta = np.transpose(beta, (2, 1, 0))
        elif beta.ndim == 3 and beta.shape[0] != beta.shape[1] and beta.shape[1] == beta.shape[2]:
            beta = np.transpose(beta, (2, 1, 0))
        if beta.ndim != 3 or beta.shape[0] != beta.shape[1]:
            raise UWAAdapterError(f"beta must resolve to [M,M,lag], got {beta.shape}")
        values = {
            "Fs": _scalar(noise, "Fs"),
            "R": _scalar(noise, "R"),
            "alpha": _scalar(noise, "alpha"),
            "fc": _scalar(noise, "fc"),
            "version": _scalar(noise, "version"),
        }
    return beta, values


def generate_noise(
    path: str | Path,
    shape: tuple[int, int],
    sample_rate_hz: float,
    receiver_indices: Sequence[int],
    seed: int = 42,
) -> np.ndarray:
    """Generate noise with the official ``noisegen`` implementation."""

    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape must be (positive samples, positive receivers)")
    _, _, noisegen, _, _ = _official_api()
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        with open_noise(path) as noise:
            generated = noisegen(shape, float(sample_rate_hz), list(receiver_indices), noise)
    finally:
        np.random.set_state(state)
    return np.asarray(generated)


def parameter_records(
    channel_info: dict[str, Any],
    noise_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Metadata-only parameter ledger; calculated metrics are added later."""

    path = str(channel_info["path"])
    records = [
        ParameterRecord(
            "Carrier Frequency",
            channel_info["carrier_hz"],
            "Hz",
            ValueOrigin.METADATA,
            "high",
            f"{path}:params.fc",
            "Read with official load_channel.",
        ),
        ParameterRecord(
            "CIR Delay Sampling Rate",
            channel_info["fs_delay_hz"],
            "Hz",
            ValueOrigin.METADATA,
            "high",
            f"{path}:params.fs_delay",
        ),
        ParameterRecord(
            "CIR Time Sampling Rate",
            channel_info["fs_time_hz"],
            "Hz",
            ValueOrigin.METADATA,
            "high",
            f"{path}:params.fs_time",
        ),
        ParameterRecord(
            "SNR",
            None,
            "dB",
            ValueOrigin.UNAVAILABLE,
            "high",
            path,
            limitations="Channel and noise models are normalized separately; no measured link SNR is encoded.",
        ),
        ParameterRecord(
            "Actual Path Loss",
            None,
            "dB",
            ValueOrigin.UNAVAILABLE,
            "high",
            path,
            limitations="h_hat is normalized for replay and preserves relative receiver power, not absolute path loss.",
        ),
    ]
    if noise_info:
        noise_path = str(noise_info["path"])
        records.extend(
            [
                ParameterRecord(
                    "Acoustic Bandwidth",
                    noise_info["bandwidth_hz"],
                    "Hz",
                    ValueOrigin.METADATA,
                    "high",
                    f"{noise_path}:R",
                    limitations="In a noise file R denotes bandwidth, not symbol rate.",
                ),
                ParameterRecord(
                    "Noise Alpha",
                    noise_info["alpha"],
                    "dimensionless",
                    ValueOrigin.METADATA,
                    "high",
                    f"{noise_path}:alpha",
                ),
                ParameterRecord(
                    "Noise Beta",
                    noise_info["beta_shape_stored_or_loaded"],
                    "coefficient tensor shape",
                    ValueOrigin.METADATA,
                    "high",
                    f"{noise_path}:beta",
                    "Spatiotemporal mixing coefficients; values are not reduced to one PSD scalar.",
                ),
            ]
        )
    else:
        records.extend(
            [
                ParameterRecord(
                    "Acoustic Bandwidth",
                    None,
                    "Hz",
                    ValueOrigin.UNAVAILABLE,
                    "low",
                    path,
                    limitations="No paired noise metadata or explicit bandwidth field was supplied.",
                ),
                ParameterRecord(
                    "Noise Alpha",
                    None,
                    "dimensionless",
                    ValueOrigin.UNAVAILABLE,
                    "high",
                    path,
                    limitations="No paired UWA noise model supplied.",
                ),
            ]
        )
    return [record.to_dict() for record in records]


def official_replay(*args, **kwargs):
    """Thin, explicit wrapper around the official replay function."""

    _, _, _, replay, _ = _official_api()
    return replay(*args, **kwargs)


def official_unpack(*args, **kwargs):
    """Thin, explicit wrapper around official unpack; never called implicitly."""

    _, _, _, _, unpack = _official_api()
    return unpack(*args, **kwargs)

