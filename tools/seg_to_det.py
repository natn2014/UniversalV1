"""Make a YOLO detection (box) dataset from a YOLO segmentation dataset: each
polygon becomes its bounding box. The images are hard-linked (no extra disk
space when on the same drive, else copied).

    .venv/bin/python tools/seg_to_det.py datasets/d92_seg_light datasets/d92_det_light

Same class names, same train / val split, so a box model and a seg model
trained on the two are directly comparable. Train with tools/train_seg.py
and --model yolo26n.pt.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml


def poly_to_box(line: str) -> str:
    """"cls x1 y1 x2 y2 ..." (normalised polygon) -> "cls cx cy w h"."""
    parts = line.split()
    if len(parts) == 5:
        return line.strip()  # already a box
    cls, xy = parts[0], [float(v) for v in parts[1:]]
    xs, ys = xy[0::2], xy[1::2]
    x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
    y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    src, out = args.src.resolve(), args.out.resolve()
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    n_img = n_box = 0
    for split_dir in sorted((src / "images").iterdir()):
        split = split_dir.name
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for im in sorted(split_dir.iterdir()):
            if im.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            link_or_copy(im, out / "images" / split / im.name)
            lab = src / "labels" / split / (im.stem + ".txt")
            lines = [poly_to_box(l) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            (out / "labels" / split / (im.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
    data = yaml.safe_load((src / "data.yaml").read_text())
    data["path"] = str(out)
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"{out}: {n_img} images, {n_box} boxes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
