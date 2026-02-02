from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import BackendInfo, DetectorBackend
from ..types import Detection


class FasterRCNNTorchvisionBackend(DetectorBackend):
    """
    Faster R-CNN ResNet-50 FPN backend via `torchvision`.

    Notes:
    - Torchvision COCO labels are 1..90 with background=0 and some missing ids.
    - We use weights meta categories for class names.
    """

    def __init__(self, device: str = "auto"):
        import torch
        import torchvision
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
        )

        self._device = device
        if device == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                dev = "mps"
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

        # Preprocessing transform from weights
        self._preprocess = weights.transforms()

    def info(self) -> BackendInfo:
        return BackendInfo(
            name="Faster R-CNN (torchvision) ResNet-50 FPN",
            version=self._torchvision_version,
            weights=str(self._weights_enum),
            device=str(self._torch_device),
        )

    def coco_classes(self) -> Sequence[str]:
        # categories[0] is "__background__"
        return self._categories

    def detect(self, frame_bgr, conf_threshold: float) -> List[Detection]:
        import torch

        # OpenCV BGR uint8 -> RGB float tensor expected by weights transform
        frame_rgb = frame_bgr[:, :, ::-1].copy()
        img = torch.from_numpy(frame_rgb).to(torch.uint8)
        img = img.permute(2, 0, 1)  # HWC -> CHW

        # Apply weights transforms (includes float conversion & normalization)
        x = self._preprocess(img).to(self._torch_device)

        with torch.inference_mode():
            out = self._model([x])[0]

        boxes = out["boxes"].detach().to("cpu").numpy()
        scores = out["scores"].detach().to("cpu").numpy()
        labels = out["labels"].detach().to("cpu").numpy().astype(int)

        dets: List[Detection] = []
        for (x1, y1, x2, y2), s, k in zip(boxes, scores, labels):
            if float(s) < float(conf_threshold):
                break  # torchvision returns sorted by score desc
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

