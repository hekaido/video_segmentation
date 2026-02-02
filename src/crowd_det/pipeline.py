from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Set, Tuple

import cv2
from tqdm import tqdm

from .backends.base import DetectorBackend
from .utils import draw_detections, filter_detections


@dataclass
class TimingStats:
    n_frames: int = 0
    preprocess_s: float = 0.0
    inference_s: float = 0.0
    postprocess_s: float = 0.0
    total_s: float = 0.0

    def summary(self) -> Dict[str, float]:
        if self.n_frames == 0:
            return {
                "frames": 0,
                "pre_ms": 0.0,
                "infer_ms": 0.0,
                "post_ms": 0.0,
                "total_ms": 0.0,
                "fps": 0.0,
            }
        pre = 1000.0 * self.preprocess_s / self.n_frames
        inf = 1000.0 * self.inference_s / self.n_frames
        post = 1000.0 * self.postprocess_s / self.n_frames
        tot = 1000.0 * self.total_s / self.n_frames
        fps = self.n_frames / self.total_s if self.total_s > 0 else 0.0
        return {
            "frames": self.n_frames,
            "pre_ms": pre,
            "infer_ms": inf,
            "post_ms": post,
            "total_ms": tot,
            "fps": fps,
        }


def process_video(
    *,
    backend: DetectorBackend,
    input_path: Path,
    output_path: Path,
    allowed_classes: Optional[Set[str]],
    conf_threshold: float,
    max_frames: Optional[int] = None,
    output_fps: Optional[float] = None,
) -> TimingStats:
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = float(output_fps) if output_fps is not None else (float(in_fps) if in_fps > 0 else 25.0)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create VideoWriter for: {output_path}")

    stats = TimingStats()
    backend.validate_class_filter(allowed_classes)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames is not None:
        total_frames = min(total_frames, int(max_frames)) if total_frames > 0 else int(max_frames)

    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Processing", unit="frame")

    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break

            dets = backend.detect(frame, conf_threshold=conf_threshold)
            t2 = time.perf_counter()

            dets = filter_detections(dets, allowed_classes=allowed_classes, conf_threshold=conf_threshold)
            draw_detections(frame, dets)
            writer.write(frame)
            t3 = time.perf_counter()

            stats.n_frames += 1
            stats.preprocess_s += (t1 - t0)
            stats.inference_s += (t2 - t1)
            stats.postprocess_s += (t3 - t2)
            stats.total_s += (t3 - t0)

            pbar.update(1)

            if max_frames is not None and stats.n_frames >= int(max_frames):
                break
    finally:
        pbar.close()
        cap.release()
        writer.release()

    return stats

