#!/usr/bin/env bash
# One label set, both model kinds. After labelling (or adding) D92 photos:
#
#   tools/d92_datasets.sh [PHOTOS]        (default D92-Image/D92)
#
# 1. Pre-label new photos (no .json yet) with the current seg model, so you
#    only correct them:      .venv/bin/python tools/prelabel_seg.py weights/d92_quarter_glass_seg.pt PHOTOS
# 2. Check / fix polygons:   tools/label_d92.sh PHOTOS
#    Draw polygons (seg concept). The box (detection concept) is made from
#    each polygon, so nothing is labelled twice.
# 3. This script:
#      datasets/d92_seg        polygons, train / val split by photo session
#      datasets/d92_seg_light  + 4 lighting copies per training photo
#      datasets/d92_det_light  the same with boxes instead of polygons
#      datasets/d92_stress     60 relit / flipped / dark val photos for eval_seg.py
# 4. Train both (GPU machine), then compare accuracy and speed:
#      tools/train_d92_compare.sh  (or tools/train_seg.py one by one)
#      .venv/bin/python tools/eval_seg.py <best.pt> D92-Image/D92
#      .venv/bin/python tools/bench_models.py <seg best.pt> <det best.pt>
set -euo pipefail
cd "$(dirname "$0")/.."
PHOTOS="${1:-D92-Image/D92}"
PY=.venv/bin/python
$PY tools/labelme_to_yoloseg.py "$PHOTOS" datasets/d92_seg
$PY tools/light_aug_seg.py datasets/d92_seg datasets/d92_seg_light
$PY tools/seg_to_det.py datasets/d92_seg_light datasets/d92_det_light
S=datasets/d92_stress
rm -rf "$S" && mkdir -p "$S"
$PY - "$S" <<'EOF'
import glob, os, random, sys
import cv2
sys.path.insert(0, "tools")
from light_aug_seg import relight
out, rng = sys.argv[1], random.Random(99)
for p in sorted(glob.glob("datasets/d92_seg/images/val/*.jpg")):
    s, im = os.path.basename(p)[:-4], cv2.imread(p)
    for k in range(3):
        cv2.imwrite(f"{out}/{s}_T{k}.jpg", relight(im, rng))
    cv2.imwrite(f"{out}/{s}_LR.jpg", cv2.flip(im, 1))
    cv2.imwrite(f"{out}/{s}_UD.jpg", cv2.flip(im, 0))
    cv2.imwrite(f"{out}/{s}_DARK.jpg", cv2.convertScaleAbs(im, alpha=0.35))
print(f"{out}: {len(os.listdir(out))} stress images")
EOF
