from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set, Tuple

import cv2

from .types import Detection


def parse_classes_arg(arg: Optional[str]) -> Optional[List[str]]:
    if arg is None:
        return None
    s = arg.strip()
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def normalize_class_filter(classes: Optional[Sequence[str]]) -> Optional[Set[str]]:
    if not classes:
        return None
    return {c.strip().lower() for c in classes if c.strip()}


def filter_detections(
    detections: Iterable[Detection],
    allowed_classes: Optional[Set[str]],
    conf_threshold: float,
) -> List[Detection]:
    out: List[Detection] = []
    for d in detections:
        if d.conf < conf_threshold:
            continue
        if allowed_classes is not None and d.cls_name.lower() not in allowed_classes:
            continue
        out.append(d)
    return out


def draw_detections(
    frame_bgr,
    detections: Sequence[Detection],
    color: Tuple[int, int, int] = (0, 255, 0),
) -> None:
    h, w = frame_bgr.shape[:2]
    thickness = max(1, int(round(min(h, w) / 400)))
    font_scale = max(0.4, min(1.0, min(h, w) / 900))
    for d in detections:
        x1, y1, x2, y2 = d.xyxy
        x1i, y1i, x2i, y2i = map(int, map(round, (x1, y1, x2, y2)))
        x1i = max(0, min(w - 1, x1i))
        x2i = max(0, min(w - 1, x2i))
        y1i = max(0, min(h - 1, y1i))
        y2i = max(0, min(h - 1, y2i))
        cv2.rectangle(frame_bgr, (x1i, y1i), (x2i, y2i), color, thickness)

        label = f"{d.cls_name} {d.conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        y_text = max(0, y1i - th - baseline - 3)
        cv2.rectangle(
            frame_bgr,
            (x1i, y_text),
            (x1i + tw + 4, y_text + th + baseline + 4),
            color,
            -1,
        )
        cv2.putText(
            frame_bgr,
            label,
            (x1i + 2, y_text + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

