from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Detection:
    xyxy: Tuple[float, float, float, float]
    conf: float
    cls_id: int
    cls_name: str

