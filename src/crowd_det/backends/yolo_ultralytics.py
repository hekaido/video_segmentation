from __future__ import annotations

from typing import List, Sequence

import numpy as np
import ultralytics
from ultralytics import YOLO

from .base import BackendInfo, DetectorBackend
from ..types import Detection


class YOLOUltralyticsBackend(DetectorBackend):
    def __init__(self, weights: str = "yolov8n.pt", device: str = "auto"):
        self._weights = weights
        self._device = device
        self._model = YOLO(weights)

        names = self._model.names
        if isinstance(names, dict):
            self._classes = [names[i] for i in range(len(names))]
        else:
            self._classes = list(names)

    def info(self) -> BackendInfo:
        return BackendInfo(
            name="YOLO (Ultralytics)",
            version=str(getattr(ultralytics, "__version__", "unknown")),
            weights=self._weights,
            device=self._device,
        )

    def coco_classes(self) -> Sequence[str]:
        return self._classes

    def detect(self, frame_bgr, conf_threshold: float) -> List[Detection]:
        results = self._model.predict(
            source=frame_bgr,
            verbose=False,
            conf=float(conf_threshold),
            device=None if self._device == "auto" else self._device,
        )
        if not results:
            return []
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return []

        boxes = r0.boxes
        xyxy = boxes.xyxy.detach().cpu().numpy()  # (N,4)
        conf = boxes.conf.detach().cpu().numpy()  # (N,)
        cls = boxes.cls.detach().cpu().numpy().astype(int)  # (N,)

        dets: List[Detection] = []
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            name = self._classes[k] if 0 <= k < len(self._classes) else str(k)
            dets.append(
                Detection(
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    conf=float(c),
                    cls_id=int(k),
                    cls_name=name,
                )
            )
        return dets

