"""Machine-readable provenance for every reported parameter.

The analyzer never represents a configured value as a field measurement.  The
``origin`` vocabulary is intentionally small so CSV, JSON, the Streamlit UI and
paper tables use the same distinction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class ValueOrigin(str, Enum):
    MEASURED_CALCULATED = "measured_calculated"
    METADATA = "metadata"
    ESTIMATED = "estimated"
    ASSUMPTION = "assumption"
    UNAVAILABLE = "unavailable"
    GENERATED_FROM_MEASURED_MODEL = "generated_from_measured_model"


def jsonable(value: Any) -> Any:
    """Convert NumPy/path/enum values to JSON-safe Python values."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class ParameterRecord:
    parameter: str
    value: Any
    unit: str
    origin: ValueOrigin
    confidence: str
    source: str
    method: str = ""
    limitations: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(asdict(self))


ORIGIN_LABELS_KO = {
    ValueOrigin.MEASURED_CALCULATED.value: "실측 데이터에서 계산",
    ValueOrigin.METADATA.value: "파일/공식 메타데이터",
    ValueOrigin.ESTIMATED.value: "추정값",
    ValueOrigin.ASSUMPTION.value: "사용자/실험 가정",
    ValueOrigin.UNAVAILABLE.value: "측정 불가 또는 없음",
    ValueOrigin.GENERATED_FROM_MEASURED_MODEL.value: "실측 모델에서 생성",
}
