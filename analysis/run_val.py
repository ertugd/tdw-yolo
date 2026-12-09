"""Repeated test evaluation that stores the predictions of every test image (save_json).
Usage: python run_val.py <data_key> <tag> [<tag> ...]
Example: python run_val.py visdrone visdrone__tdw_s0 visdrone__baseline_s0
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))   # Modules/ must be importable for custom layers
from config import DATA, VAL, weights
from ultralytics import YOLO

key, tags = sys.argv[1], sys.argv[2:]
device = os.environ.get('DEVICE', 'cpu')
for t in tags:
    out = VAL / t
    if (out / 'metrics.json').exists():
        print('skip', t); continue
    t0 = time.time()
    r = YOLO(str(weights(t))).val(data=str(DATA[key] / 'data.yaml'), split='test', imgsz=640, batch=8, conf=0.001, iou=0.7,
                                 max_det=300, save_json=True, device=device, project=str(VAL), name=t, exist_ok=True,
                                 plots=False, verbose=False)
    m = {'mAP50': float(r.box.map50), 'mAP50-95': float(r.box.map), 'P': float(r.box.mp), 'R': float(r.box.mr),
         'time_s': time.time() - t0}
    json.dump(m, open(out / 'metrics.json', 'w'))
    print(t, m, flush=True)
