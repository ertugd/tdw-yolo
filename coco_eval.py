"""COCO-style AP and AR by object size (AP_S / AP_M / AP_L) for the test sets.

Ultralytics does not split the mAP by object size. The area limits are the COCO limits, measured in the ORIGINAL
image: small < 32^2, medium < 96^2, large >= 96^2 pixels.

Requires pycocotools (pip install pycocotools). Without it this step is skipped, and the other metrics are not affected.
"""

from __future__ import annotations

import json
from pathlib import Path

def available() -> bool:
    try:
        import pycocotools  # noqa: F401
        return True
    except ImportError:
        return False


def build_gt(names: dict[int, str], yolo_dir: Path) -> Path:
    """Veri setinin (yolo_dir) test etiketlerinden COCO GT json'u (bir kez) uretir."""
    gt_json = Path(yolo_dir) / "test_coco_gt.json"
    if gt_json.exists():
        return gt_json
    from PIL import Image

    images, anns, aid = [], [], 1
    for lbl in sorted((Path(yolo_dir) / "labels" / "test").glob("*.txt")):
        # same image id as Ultralytics save_json: numeric name -> int, otherwise the name (VisDrone)
        iid = int(lbl.stem) if lbl.stem.isnumeric() else lbl.stem
        # image sizes are read per image; AI-TOD uses png, the other datasets jpg
        img = next(p for p in (Path(yolo_dir) / "images" / "test" / f"{lbl.stem}{e}" for e in (".jpg", ".png")) if p.exists())
        img_w, img_h = Image.open(img).size
        images.append({"id": iid, "file_name": img.name, "width": img_w, "height": img_h})
        for line in lbl.read_text().splitlines():
            c, cx, cy, w, h = line.split()
            w, h = float(w) * img_w, float(h) * img_h
            x, y = float(cx) * img_w - w / 2, float(cy) * img_h - h / 2
            anns.append({"id": aid, "image_id": iid, "category_id": int(c) + 1, "bbox": [x, y, w, h],
                         "area": w * h, "iscrowd": 0})
            aid += 1
    cats = [{"id": i + 1, "name": n} for i, n in sorted(names.items())]
    gt_json.write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    return gt_json


def coco_metrics(pred_json: Path, names: dict[int, str], yolo_dir: Path) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # ids are always converted to text: in AI-TOD some names are numeric and others are text, which pycocotools cannot sort.
    # for datasets with one id type (VisDrone, SIMD) the result does not change.
    g = json.loads(Path(build_gt(names, yolo_dir)).read_text())
    for im in g["images"]:
        im["id"] = str(im["id"])
    for a in g["annotations"]:
        a["image_id"] = str(a["image_id"])
    gt = COCO()
    gt.dataset = g
    gt.createIndex()
    preds = json.loads(Path(pred_json).read_text())
    for p in preds:
        p["image_id"] = str(p["image_id"])
    dt = gt.loadRes(preds)
    ev = COCOeval(gt, dt, "bbox")
    # same as Ultralytics max_det=300. pycocotools summarizes the overall AP with 100 detections,
    # so 100 is kept in the list, and the overall AP is computed below with 300 detections.
    ev.params.maxDets = [1, 100, 300]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    p = ev.eval["precision"][:, :, :, 0, -1]  # [IoU, recall, class, area=all, maxDets=300]
    return {"coco_AP": float(p[p > -1].mean()), "coco_AP50": s[1], "coco_AP75": s[2], "APs": s[3], "APm": s[4],
            "APl": s[5], "ARs": s[9], "ARm": s[10], "ARl": s[11]}
