"""How fast each Part Check model runs, the way the app calls it.

    .venv/bin/python tools/bench_models.py weights/a.pt weights/b.pt [weights/c.engine ...]
                     [--images D92-Image/D92] [--frame 1920x1080] [--runs 50]

Each model gets the same frames: the photos resized to the camera's frame
size (default 1080p, the Dahua main stream), run through the app's own
predictor (YoloSegPredictor: model at its training image size, masks /
boxes turned into outlines). Prints ms per frame (mean and 95th percentile)
and frames per second, plus the same for 2 stations sharing the GPU (half
each). Numbers are for THIS machine: run it on the Jetson for the line
(with .engine files from tools/export_trt.py there).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.vision.segment import YoloSegPredictor, _engine_imgsz, _train_imgsz  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def load_frames(folder: Path, size, limit: int):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[:limit]
    return [cv2.resize(cv2.imread(str(p)), size, interpolation=cv2.INTER_AREA) for p in paths]


def bench(path: Path, frames, runs: int, conf: float):
    from ultralytics import YOLO
    model = YOLO(str(path))
    imgsz = _train_imgsz(model) or (_engine_imgsz(path) if path.suffix == ".engine" else None)
    predictor = YoloSegPredictor(model, imgsz)
    for f in frames[:5]:  # warm up: CUDA kernels, cuDNN autotune
        predictor(f, conf)
    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        predictor(frames[i % len(frames)], conf)
        times.append((time.perf_counter() - t0) * 1000)
    return model.task, imgsz, float(np.mean(times)), float(np.percentile(times, 95))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--images", type=Path, default=ROOT / "D92-Image" / "D92")
    ap.add_argument("--frame", default="1920x1080", help="camera frame size WxH")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args(argv)
    w, h = (int(v) for v in args.frame.lower().split("x"))
    frames = load_frames(args.images, (w, h), 20)
    if not frames:
        raise SystemExit(f"no images in {args.images}")
    print(f"{len(frames)} frames at {w}x{h}, {args.runs} runs per model\n")
    print(f"{'model':42s} {'task':8s} {'imgsz':>5s} {'ms':>7s} {'p95':>7s} {'fps':>6s} {'2 stations':>11s}")
    for path in args.models:
        task, imgsz, mean, p95 = bench(path, frames, args.runs, args.conf)
        print(f"{path.name:42s} {task:8s} {imgsz or '-':>5} {mean:7.1f} {p95:7.1f} {1000 / mean:6.1f} "
              f"{500 / mean:7.1f} fps each")
    return 0


if __name__ == "__main__":
    sys.exit(main())
