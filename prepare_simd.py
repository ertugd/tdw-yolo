"""SIMD (Satellite Imagery Multi-vehicles Dataset) -> YOLO format.

Source: <TDW_DATA_ROOT>/SIMD/raw/{train.tar.gz, val.tar.gz, annotations.zip} (official Google Drive links,
        github.com/ihians/simd). 5000 images (1024x768), 15 classes; YOLO labels (annotations/yolo, the same as pascal_voc).
Output: <TDW_DATA_ROOT>/SIMD/yolo/{images,labels}/{train,val,test} + data.yaml

Split: official validation (1000) = test. The official training set (4000) is shuffled with a fixed seed into
train 3500 / val 500 (selection on val, report on test). Images are hard-linked, not copied.
"""

from __future__ import annotations

import argparse
import os
import random
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__import__("os").environ.get("TDW_DATA_ROOT", Path(__file__).resolve().parents[3])) / "SIMD"
RAW, OUT = ROOT / "raw", ROOT / "yolo"
LABELS = RAW / "annotations" / "yolo"
# class order: checked by matching the annotations/yolo ids with the pascal_voc names (5000/5000 images)
NAMES = ["car", "truck", "van", "long vehicle", "bus", "airliner", "propeller aircraft", "trainer aircraft",
         "chartered aircraft", "fighter aircraft", "others", "stair truck", "pushback truck", "helicopter", "boat"]
N_VAL = 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d, arc in (("training", "train.tar.gz"), ("validation", "val.tar.gz")):
        if not (RAW / d).exists():
            with tarfile.open(RAW / arc) as t:
                t.extractall(RAW)
    if not LABELS.exists():
        with zipfile.ZipFile(RAW / "annotations.zip") as z:
            z.extractall(RAW)
    train = sorted((RAW / "training").glob("*.jpg"))
    random.Random(a.seed).shuffle(train)
    splits = {"train": train[N_VAL:], "val": train[:N_VAL], "test": sorted((RAW / "validation").glob("*.jpg"))}
    for split, imgs in splits.items():
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        cnt = Counter()
        for img in imgs:
            dst = OUT / "images" / split / img.name
            if not dst.exists():
                os.link(img, dst)
            lines = [l.strip() for l in (LABELS / f"{img.stem}.txt").read_text().splitlines() if l.strip()]
            cnt.update(int(l.split()[0]) for l in lines)
            (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"{split:5s}: {len(imgs)} images, {sum(cnt.values())} boxes, per class {[cnt[i] for i in range(len(NAMES))]}")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"nc: {len(NAMES)}\nnames:\n{names}\n", encoding="utf-8")
    for c in OUT.glob("labels/*.cache"):
        c.unlink()
    print("yazildi:", OUT / "data.yaml")


if __name__ == "__main__":
    main()
