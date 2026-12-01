"""Build a TensorRT engine of a YOLO model ON THE DEVICE THAT RUNS IT (an
engine only works on the GPU / TensorRT version it was built with, so build
it on the Jetson Orin Nano itself), then time it.

    .venv/bin/python tools/export_trt.py weights/d92_quarter_glass_seg.pt [--imgsz 1600] [--fp32]

Writes <model>.engine next to the .pt. The app's AI tools (Part Check,
Orientation) load that .engine instead of the .pt when it exists, with no
other setting. Delete the .engine to go back to the .pt, and build it again
after retraining (a new .pt) or a JetPack upgrade.

Takes ~5-15 min on an Orin Nano; close the app first (memory).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ultralytics wants the pip "tensorrt-cu13" (10.x) and tries to pip-install it
# during an export. This Jetson uses the system TensorRT 11 (linked into the
# venv); the install fails or hangs on a slow link (25 min on 2026-12-01), so
# turn its AutoUpdate off: it then only warns and exports with TensorRT 11.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def train_imgsz(pt: Path):
    import torch
    ckpt = torch.load(str(pt), map_location="cpu", weights_only=False)
    size = (ckpt.get("train_args") or {}).get("imgsz")
    return max(size) if isinstance(size, (list, tuple)) else size


def bench(model_path: Path, imgsz: int, task: str, runs: int = 30) -> float:
    from ultralytics import YOLO
    model = YOLO(str(model_path), task=task)  # an .engine does not say by itself
    frame = (np.random.rand(1080, 1920, 3) * 255).astype(np.uint8)
    for _ in range(3):
        model.predict(frame, imgsz=imgsz, retina_masks=True, verbose=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(frame, imgsz=imgsz, retina_masks=True, verbose=False)
    return (time.perf_counter() - t0) / runs * 1000


def fp16_onnx_without_modelopt() -> None:
    """TensorRT 11 is strongly typed: FP16 must be baked into the ONNX first.
    Ultralytics does that with NVIDIA ModelOpt, whose pip package pulls a
    second (CPU) onnxruntime next to onnxruntime-gpu. Without ModelOpt, convert
    with onnxconverter-common instead (inputs / outputs stay FP32)."""
    try:
        import modelopt  # noqa: F401
        return
    except ImportError:
        pass
    import onnx
    from onnxconverter_common import float16
    from ultralytics.utils.export import engine

    def to_fp16(onnx_file, quantize, dataset, shape, dynamic, prefix):
        if quantize != 16:
            raise SystemExit("INT8 with TensorRT 11 needs NVIDIA ModelOpt (pip install nvidia-modelopt[onnx])")
        out = str(Path(onnx_file).with_suffix(".fp16.onnx"))
        print(f"{prefix} converting ONNX to FP16 with onnxconverter-common...")
        model = float16.convert_float_to_float16(onnx.load(onnx_file), keep_io_types=True)
        onnx.save(model, out)
        return out

    engine.modelopt_quantize_onnx = to_fp16


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", type=Path, help="the .pt to convert")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size it was trained at")
    ap.add_argument("--fp32", action="store_true", help="full precision (slower; default FP16)")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args(argv)
    pt = args.model.resolve()
    if pt.suffix != ".pt" or not pt.exists():
        raise SystemExit(f"{pt}: give an existing .pt")
    imgsz = args.imgsz or train_imgsz(pt) or 640
    from ultralytics import YOLO
    if not args.fp32:
        fp16_onnx_without_modelopt()
    print(f"exporting {pt.name} at {imgsz} px, {'FP32' if args.fp32 else 'FP16'} (several minutes)...")
    source = YOLO(str(pt))
    task = source.task  # "segment" or "detect"
    out = Path(source.export(format="engine", imgsz=imgsz, half=not args.fp32, device=0))
    print(f"engine: {out}")
    if not args.no_bench:
        ms_pt, ms_trt = bench(pt, imgsz, task), bench(out, imgsz, task)
        print(f"speed per frame at {imgsz} px:  .pt {ms_pt:.0f} ms   .engine {ms_trt:.0f} ms")
        print("Two stations: each is checked about every "
              f"{2 * ms_trt:.0f} ms when both are busy (Settings > OCR / code rate sets how often).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
