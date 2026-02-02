from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set

from ..types import Detection


@dataclass(frozen=True)
class BackendInfo:
    name: str
    version: str
    weights: str
    device: str


class DetectorBackend(ABC):

    @abstractmethod
    def info(self) -> BackendInfo:
        raise NotImplementedError

    @abstractmethod
    def coco_classes(self) -> Sequence[str]: 
        raise NotImplementedError

    @abstractmethod
    def detect(self, frame_bgr, conf_threshold: float) -> List[Detection]:
        raise NotImplementedError

    def validate_class_filter(self, allowed: Optional[Set[str]]) -> None:
        if allowed is None:
            return
        known = {c.lower() for c in self.coco_classes()}
        unknown = sorted([c for c in allowed if c.lower() not in known])
        if unknown:
            raise ValueError(
                f"Unknown COCO classes for this backend: {unknown}. "
                f"Example valid class: 'person'."
            )

