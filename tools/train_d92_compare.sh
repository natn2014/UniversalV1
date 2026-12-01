#!/bin/bash
# D92: box (detect) vs seg, at 1600 and 1280 px; same data, split and augmentation as seg v3.
cd "$(dirname "$0")/.." || exit 1
COMMON="--epochs 150 --batch 6 --patience 60 --mirror --flip-ud --hsv-v 0.5"
.venv/bin/python tools/train_seg.py datasets/d92_det_light --model yolo26n.pt     --name d92_det1600 --imgsz 1600 $COMMON || exit 1
.venv/bin/python tools/train_seg.py datasets/d92_det_light --model yolo26n.pt     --name d92_det1280 --imgsz 1280 $COMMON || exit 1
.venv/bin/python tools/train_seg.py datasets/d92_seg_light --model yolo26n-seg.pt --name d92_seg1280 --imgsz 1280 $COMMON || exit 1
echo ALL DONE
