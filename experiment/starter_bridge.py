"""Load analyzer YAML and expose commands/configs understood by the starter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_structured(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    payload = yaml.safe_load(text) if source.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"configuration must be a mapping: {source}")
    return payload


def starter_support_summary() -> dict[str, Any]:
    return {
        "training_backends": ["awgn", "fixed_multipath", "random_phase_multipath", "residual_doppler"],
        "measured_replay_training": False,
        "measured_replay_evaluation": "separate evaluation-only bridge",
        "semantic_interface": "src.feature_codec.FeatureJSCCCodec",
        "semantic_results_available": False,
        "limitations": [
            "integer delays at one complex sample per symbol",
            "narrowband Doppler phase rotation, no wideband time scaling",
            "post-channel finite-frame SNR normalization",
            "no pulse shaping, synchronization, equalizer, path loss, modem overhead or cross-frame ISI",
        ],
    }

