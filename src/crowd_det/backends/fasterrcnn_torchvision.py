from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
import torchvision
from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
        )

from .base import BackendInfo, DetectorBackend
from ..types import Detection



class FasterRCNNTorchvisionBackend(DetectorBackend):
    def __init__(self, device: str = "auto"):
        self._device = device
        if device == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            else:
                dev = "cpu"
        else:
            dev = device
        self._torch_device = torch.device(dev)

        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self._weights_enum = weights
        self._model = fasterrcnn_resnet50_fpn(weights=weights)
        self._model.eval()
        self._model.to(self._torch_device)

        self._categories = list(weights.meta["categories"])
        self._torchvision_version = str(getattr(torchvision, "__version__", "unknown"))

        self._preprocess = weights.transforms()

    def info(self) -> BackendInfo:
        return BackendInfo(
            name="Faster R-CNN (torchvision) ResNet-50 FPN",
            version=self._torchvision_version,
            weights=str(self._weights_enum),
            device=str(self._torch_device),
        )

    def coco_classes(self) -> Sequence[str]:
        return self._categories

    def detect(self, frame_bgr, conf_threshold: float) -> List[Detection]:
        frame_rgb = frame_bgr[:, :, ::-1].copy() #BGR -> RGB
        img = torch.from_numpy(frame_rgb).to(torch.uint8)
        img = img.permute(2, 0, 1)  # HWC -> CHW

        x = self._preprocess(img).to(self._torch_device)

        with torch.inference_mode():
            out = self._model([x])[0]

        boxes = out["boxes"].detach().to("cpu").numpy()
        scores = out["scores"].detach().to("cpu").numpy()
        labels = out["labels"].detach().to("cpu").numpy().astype(int)

        dets: List[Detection] = []
        for (x1, y1, x2, y2), s, k in zip(boxes, scores, labels):
            if float(s) < float(conf_threshold):
                break
            name = self._categories[k] if 0 <= k < len(self._categories) else str(k)
            dets.append(
                Detection(
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    conf=float(s),
                    cls_id=int(k),
                    cls_name=name,
                )
            )
        return dets

