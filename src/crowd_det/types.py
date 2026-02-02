from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Detection:
    """
    Normalized detection container used by all backends.

    xyxy: pixel coordinates in the original frame (x1, y1, x2, y2)
    conf: confidence score in [0, 1]
    cls_id: integer class id in COCO indexing used by the backend
    cls_name: human-readable COCO class name
    """

    xyxy: Tuple[float, float, float, float]
    conf: float
    cls_id: int
    cls_name: str

