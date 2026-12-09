"""VisDrone2019-DET -> YOLO format.

Source: <TDW_DATA_ROOT>/VisDrone2019-DET/raw/VisDrone2019-DET-{train,val,test-dev}.zip (Ultralytics assets mirror).
Output: <TDW_DATA_ROOT>/VisDrone2019-DET/yolo/{images,labels}/{train,val,test} + data.yaml

Standard VisDrone split: train 6,471 / val 548 / test = test-dev 1,610 (selection on val, report on test).
Label line: x,y,w,h,score,category,truncation,occlusion. score=0 (category 0, "ignored regions") and category 11
("others") are skipped. Categories 1..10 -> 0..9, as in the Ultralytics VisDrone.yaml. Images are hard-linked.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__import__("os").environ.get("TDW_DATA_ROOT", Path(__file__).resolve().parents[3])) / "VisDrone2019-DET"
RAW, OUT = ROOT / "raw", ROOT / "yolo"
SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert(split: str, src: Path) -> tuple[int, int]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for img in sorted((src / "images").glob("*.jpg")):
        dst = OUT / "images" / split / img.name
        if not dst.exists():
            os.link(img, dst)
        w, h = Image.open(img).size
        lines = []
        for row in (src / "annotations" / f"{img.stem}.txt").read_text().splitlines():
            r = row.strip().rstrip(",").split(",")
            if len(r) < 6 or r[4] == "0" or not 1 <= int(r[5]) <= 10:
                continue
            x, y, bw, bh = map(int, r[:4])
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{int(r[5]) - 1} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img, n_box = n_img + 1, n_box + len(lines)
    return n_img, n_box


def main():
    for split, name in SPLITS.items():
        src = RAW / name
        if not src.exists():
            with zipfile.ZipFile(RAW / f"{name}.zip") as z:
                z.extractall(RAW)
        print(f"{split:5s} {name:26s} images={{}} boxes={{}}".format(*convert(split, src)))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"nc: {len(NAMES)}\nnames:\n{names}\n", encoding="utf-8")
    for c in OUT.glob("labels/*.cache"):
        c.unlink()
    print("yazildi:", OUT / "data.yaml")


if __name__ == "__main__":
    main()
