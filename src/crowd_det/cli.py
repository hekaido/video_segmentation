from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .pipeline import process_video
from .utils import normalize_class_filter, parse_classes_arg


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crowd_det",
        description="Video object detection: YOLO vs Faster R-CNN (ResNet-50 FPN)",
    )
    p.add_argument("--model", choices=["yolo", "fasterrcnn"], required=True, help="Detector backend")
    p.add_argument("--input", required=True, help="Path to input video (e.g., crowd.mp4)")
    p.add_argument("--output", required=True, help="Path to output video (mp4)")
    p.add_argument(
        "--classes",
        default="person",
        help="Comma-separated COCO class names to keep (e.g., person,car). Empty => keep all.",
    )
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for inference (torch/ultralytics)",
    )
    p.add_argument(
        "--yolo-weights",
        default="yolov8n.pt",
        help="Ultralytics YOLO weights name/path (only for --model yolo)",
    )
    p.add_argument("--max-frames", type=int, default=None, help="Process only first N frames")
    p.add_argument("--output-fps", type=float, default=None, help="Override output FPS")
    return p


def make_backend(model: str, device: str, yolo_weights: str):
    if model == "yolo":
        from .backends.yolo_ultralytics import YOLOUltralyticsBackend

        return YOLOUltralyticsBackend(weights=yolo_weights, device=device)
    if model == "fasterrcnn":
        from .backends.fasterrcnn_torchvision import FasterRCNNTorchvisionBackend

        return FasterRCNNTorchvisionBackend(device=device)
    raise ValueError(f"Unknown model: {model}")


def main(argv: Optional[list[str]] = None) -> int:
    args = build_argparser().parse_args(argv)

    classes_list = parse_classes_arg(args.classes)
    allowed = normalize_class_filter(classes_list)

    backend = make_backend(args.model, args.device, args.yolo_weights)
    info = backend.info()
    print(f"Backend: {info.name} | version={info.version} | weights={info.weights} | device={info.device}")

    stats = process_video(
        backend=backend,
        input_path=Path(args.input),
        output_path=Path(args.output),
        allowed_classes=allowed,
        conf_threshold=float(args.conf),
        max_frames=args.max_frames,
        output_fps=args.output_fps,
    )

    s = stats.summary()
    print(
        "Done. "
        f"frames={s['frames']} "
        f"pre_ms={s['pre_ms']:.2f} "
        f"infer_ms={s['infer_ms']:.2f} "
        f"post_ms={s['post_ms']:.2f} "
        f"total_ms={s['total_ms']:.2f} "
        f"fps={s['fps']:.2f}"
    )
    return 0

