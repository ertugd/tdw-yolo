"""AI-TOD (Tiny Object Detection in Aerial Images) -> YOLO format.

Source (<TDW_DATA_ROOT>/AITOD/raw):
  ann/AI-TOD-v2/aitodv2_{train,val,test}.json   AI-TOD-v2 labels (relabelled; the images are the same as in v1)
  wo_xview/aitod_wo_xview_{train_imgs,val_img,test_imgs}.zip   official Google Drive files, images without xView (png)
  xview/train_images/*.tif   xView training set (needs a registration, downloaded by the user)
  repo/  github.com/jwwangchn/AI-TOD (only for the name list; its code is not run)
Output: <TDW_DATA_ROOT>/AITOD/yolo/{images,labels}/{train,val,test} + data.yaml

The xView crops are made in the same way as by the official tool: the name "<tif>__<x>_<y>.png" is the 800x800 crop
of the tif with the corner (x, y), smaller at the border. The size is checked against width/height in the json. The
official tool needs Python 3.7, mmcv and wwtool, so the crop is re-implemented here.
Split: official train / val / test (the test labels are public). Selection on val, report on test. Images without
objects are kept.
--no-xview: makes the subset without the xView images. This is the subset of the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__import__("os").environ.get("TDW_DATA_ROOT", Path(__file__).resolve().parents[3])) / "AITOD"
RAW, OUT = ROOT / "raw", ROOT / "yolo"
ANN = RAW / "ann" / "AI-TOD-v2"
ZIPS = {"train": "aitod_wo_xview_train_imgs.zip", "val": "aitod_wo_xview_val_img.zip", "test": "aitod_wo_xview_test_imgs.zip"}
XVIEW = re.compile(r"^(\d+)__(\d+)_(\d+)\.png$")


def unpack(split: str) -> Path:
    dst = RAW / "wo_xview" / split
    if not dst.exists() or not any(dst.rglob("*.png")):
        with zipfile.ZipFile(RAW / "wo_xview" / ZIPS[split]) as z:
            z.extractall(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-xview", action="store_true")
    a = ap.parse_args()
    names = None
    for split in ("train", "val", "test"):
        d = json.loads((ANN / f"aitodv2_{split}.json").read_text())
        cats = sorted(d["categories"], key=lambda c: c["id"])
        assert [c["id"] for c in cats] == list(range(len(cats)))
        names = names or [c["name"] for c in cats]
        src = {p.name: p for p in unpack(split).rglob("*.png")}
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        anns: dict[int, list] = {}
        for x in d["annotations"]:
            anns.setdefault(x["image_id"], []).append(x)
        tif_cache: tuple[str, object] = ("", None)
        cnt, n_img, n_xv, skipped = Counter(), 0, 0, 0
        for im in sorted(d["images"], key=lambda i: i["file_name"]):
            fn, w, h = im["file_name"], im["width"], im["height"]
            dst = OUT / "images" / split / fn
            m = XVIEW.match(fn)
            if m and fn not in src:
                if a.no_xview:
                    skipped += 1
                    continue
                if not dst.exists():
                    tif = RAW / "xview" / "train_images" / f"{m.group(1)}.tif"
                    if tif_cache[0] != tif.name:
                        tif_cache = (tif.name, cv2.imread(str(tif), cv2.IMREAD_COLOR))
                        assert tif_cache[1] is not None, f"okunamadi: {tif}"
                    x0, y0 = int(m.group(2)), int(m.group(3))
                    crop = tif_cache[1][y0:y0 + 800, x0:x0 + 800]
                    assert crop.shape[1] == w and crop.shape[0] == h, (fn, crop.shape, w, h)
                    cv2.imwrite(str(dst), crop)
                n_xv += 1
            else:
                if not dst.exists():
                    os.link(src[fn], dst)
            lines = []
            for x in anns.get(im["id"], []):
                bx, by, bw, bh = x["bbox"]
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"{x['category_id']} {(bx + bw / 2) / w:.6f} {(by + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                cnt[x["category_id"]] += 1
            (OUT / "labels" / split / f"{Path(fn).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
        print(f"{split:5s}: {n_img} images ({n_xv} xView crops, {skipped} skipped), {sum(cnt.values())} boxes, "
              f"per class {[cnt[i] for i in range(len(names))]}", flush=True)
    yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(names))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"nc: {len(names)}\nnames:\n{yaml}\n", encoding="utf-8")
    for c in OUT.glob("labels/*.cache"):
        c.unlink()
    print("yazildi:", OUT / "data.yaml")


if __name__ == "__main__":
    main()
