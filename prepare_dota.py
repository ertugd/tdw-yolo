"""DOTA-v1.0 -> YOLO format with 640-px crops and horizontal boxes.

Source: <TDW_DATA_ROOT>/DOTAv1/raw/DOTAv1.zip (Ultralytics assets mirror; official DOTA-v1.0: train 1411 / val 458 /
        test 937; YOLO-OBB labels "class x1 y1 x2 y2 x3 y3 x4 y4", normalized; difficult objects included).
Output: <TDW_DATA_ROOT>/DOTAv1/yolo/{images,labels}/{train,val,test} + data.yaml

Split (the test labels are not public): official val (458) = test. The official train set (1411) is shuffled with a
fixed seed at the level of the ORIGINAL IMAGES into train 1211 / val 200, so crops of one scene are never in two sets.
Cropping: same windows and iof rule as Ultralytics split_dota; crop 640 px (= imgsz, no rescaling), overlap 128.
Crops without objects are removed from train and kept in val/test. Oriented boxes are converted to axis-aligned
boxes (min/max of the corners, clipped to the crop). The evaluation is at the crop level (no merging).
"""

from __future__ import annotations

import argparse
import random
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ultralytics.data.split_dota import get_window_obj, get_windows, load_yolo_dota

ROOT = Path(__import__("os").environ.get("TDW_DATA_ROOT", Path(__file__).resolve().parents[3])) / "DOTAv1"
RAW, OUT = ROOT / "raw", ROOT / "yolo"
SRC = RAW / "DOTAv1"
NAMES = ["plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court",
         "ground track field", "harbor", "bridge", "large vehicle", "small vehicle", "helicopter", "roundabout",
         "soccer ball field", "swimming pool"]
CROP, GAP, N_VAL = 640, 128, 200


def tile(annos: list[dict], split: str, keep_bg: bool) -> None:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    n_tile = n_bg = 0
    cnt, small = Counter(), 0
    for k, anno in enumerate(annos):
        windows = get_windows(anno["ori_size"], (CROP,), (GAP,))
        objs = get_window_obj(anno, windows)  # OBB in pixel coordinates, per window
        im = cv2.imread(anno["filepath"])
        stem = Path(anno["filepath"]).stem
        for (x0, y0, x1, y1), lb in zip(windows.tolist(), objs):
            pw, ph = x1 - x0, y1 - y0
            lines = []
            for row in lb:
                xs, ys = row[1::2] - x0, row[2::2] - y0
                bx0, bx1 = np.clip([xs.min(), xs.max()], 0, pw)
                by0, by1 = np.clip([ys.min(), ys.max()], 0, ph)
                if bx1 - bx0 < 1 or by1 - by0 < 1:
                    continue
                c = int(row[0])
                lines.append(f"{c} {(bx0 + bx1) / 2 / pw:.6f} {(by0 + by1) / 2 / ph:.6f} "
                             f"{(bx1 - bx0) / pw:.6f} {(by1 - by0) / ph:.6f}")
                cnt[c] += 1
                small += (bx1 - bx0) * (by1 - by0) < 32**2
            if not lines and not keep_bg:
                continue
            name = f"{stem}__{CROP}__{x0}___{y0}"
            cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), im[y0:y1, x0:x1])
            (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_tile, n_bg = n_tile + 1, n_bg + (not lines)
        if (k + 1) % 200 == 0:
            print(f"  {split}: {k + 1}/{len(annos)} images", flush=True)
    n = sum(cnt.values())
    print(f"{split:5s}: {len(annos)} images -> {n_tile} crops ({n_bg} without objects), {n} boxes, "
          f"small (<32^2) {100 * small / max(n, 1):.1f}%, per class {[cnt[i] for i in range(len(NAMES))]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not SRC.exists():
        with zipfile.ZipFile(RAW / "DOTAv1.zip") as z:
            z.extractall(RAW)
    train = load_yolo_dota(str(SRC), "train")
    train.sort(key=lambda x: x["filepath"])
    random.Random(a.seed).shuffle(train)
    tile(train[N_VAL:], "train", keep_bg=False)
    tile(train[:N_VAL], "val", keep_bg=True)
    tile(load_yolo_dota(str(SRC), "val"), "test", keep_bg=True)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"nc: {len(NAMES)}\nnames:\n{names}\n", encoding="utf-8")
    for c in OUT.glob("labels/*.cache"):
        c.unlink()
    print("yazildi:", OUT / "data.yaml")


if __name__ == "__main__":
    main()
