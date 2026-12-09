"""Train and test TDW-YOLO, the baselines and the ablation variants (Ultralytics 8.4.118).

Every run starts from the COCO-pre-trained YOLOv11n weights (yolo11n.pt). Models with extra layers receive the
pre-trained weights with a layer-aligned transfer (Modules/transfer.py); the new layers start from random weights.
After training, the selected checkpoint (highest validation fitness) is evaluated once on the test split, and the
metrics are written to runs/<dataset>/<exp>_s<seed>/test_metrics.json.

Usage:
    python train.py --data visdrone --exp tdw --seeds 0 1 2
    python train.py --data aitod --exp baseline p2 tdw --seeds 0 1 2
    python train.py --data visdrone --exp ablation            # all ablation variants, seed 0
    python train.py --list                                    # experiments and datasets
An interrupted run continues when the same command is started again.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CFG = HERE / "Modules" / "cfg"
DATA_ROOT = Path(os.environ.get("TDW_DATA_ROOT", HERE.parents[2]))
DATASETS = {
    "visdrone": DATA_ROOT / "VisDrone2019-DET" / "yolo" / "data.yaml",   # prepare_visdrone.py
    "aitod": DATA_ROOT / "AITOD" / "yolo" / "data.yaml",                  # prepare_aitod.py
    "simd": DATA_ROOT / "SIMD" / "yolo" / "data.yaml",                    # prepare_simd.py
    "dota": DATA_ROOT / "DOTAv1" / "yolo" / "data.yaml",                  # prepare_dota.py
}

# T = stride-4 level (P2), D = DySample, W = DetectW (classification branch >= 64 channels), CW = cls_pw 0.5.
# Models with the P2 level use batch 8 (8 GB GPU); the library accumulates gradients to a nominal batch of 64,
# so the effective batch size is the same for all models.
EXPERIMENTS = {
    "baseline":     dict(cfg=None, batch=16, desc="YOLOv11n"),
    "cls_pw":       dict(cfg=None, batch=16, cls_pw=0.5, desc="YOLOv11n + CW"),
    "dysample":     dict(cfg="yolo11n-dysample.yaml", batch=16, desc="YOLOv11n + D"),
    "dys_clspw":    dict(cfg="yolo11n-dysample.yaml", batch=16, cls_pw=0.5, desc="YOLOv11n + D + CW"),
    "p2":           dict(cfg="yolo11n-p2.yaml", batch=8, desc="YOLOv11n-P2 (T)"),
    "p2_dys_clspw": dict(cfg="yolo11n-p2-dysample.yaml", batch=8, cls_pw=0.5, desc="T + D + CW"),
    "p2_h64":       dict(cfg="yolo11n-p2-h64.yaml", batch=8, desc="T + W"),
    "p2cls_h64":    dict(cfg="yolo11n-p2-h64.yaml", batch=8, cls_pw=0.5, desc="T + W + CW"),
    "p2dys_h64":    dict(cfg="yolo11n-p2-dysample-h64.yaml", batch=8, desc="T + D + W"),
    "tdw":          dict(cfg="yolo11n-p2-dysample-h64.yaml", batch=8, cls_pw=0.5, desc="TDW-YOLO (T + D + W + CW)"),
}
ABLATION = ["baseline", "cls_pw", "dysample", "dys_clspw", "p2", "p2_dys_clspw", "p2_h64", "p2cls_h64", "p2dys_h64", "tdw"]
TRAIN_ARGS = dict(epochs=100, imgsz=640, deterministic=True, workers=4, plots=True, exist_ok=True)


def finished(last_pt: Path) -> bool:
    import torch
    return torch.load(last_pt, map_location="cpu", weights_only=False).get("epoch", 0) == -1


def train(exp: str, data: str, seed: int, project: Path, mem_frac: float | None) -> Path:
    import torch
    import ultralytics.data.build as ul_build
    from ultralytics import YOLO
    import Modules

    Modules.register(verbose=False)
    # Ultralytics draws the data order from a fixed generator seed plus RANK; args.seed only sets the weight
    # initialization. Tying RANK to the seed makes the seed change the data order as well (seed 0 = default).
    ul_build.RANK = ul_build.RANK + 1000 * seed
    if mem_frac and torch.cuda.is_available():
        # On Windows a full GPU spills into shared system memory and becomes very slow; a cap turns this into an
        # OOM, and the task-aligned assigner then falls back to the CPU for that batch (same result).
        torch.cuda.set_per_process_memory_fraction(mem_frac, 0)
    e = EXPERIMENTS[exp]
    name = f"{exp}_s{seed}"
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"

    def no_auto_batch(trainer):
        trainer._oom_retries = 3  # never halve the batch silently after an OOM in the first epoch

    if last.exists() and finished(last):
        print(f"[{name}] training finished, skipping")
    elif last.exists():
        model = YOLO(str(last))
        model.add_callback("on_train_epoch_start", no_auto_batch)
        model.train(resume=True)
    else:
        if e["cfg"] is None:
            model = YOLO("yolo11n.pt")
        else:
            model = YOLO(str(CFG / e["cfg"]))
            Modules.load_pretrained(model, "yolo11n.pt")
        args = {**TRAIN_ARGS, "data": str(DATASETS[data]), "batch": e["batch"], "seed": seed, "cls_pw": e.get("cls_pw", 0.0)}
        model.add_callback("on_train_epoch_start", no_auto_batch)
        model.train(**args, device=0 if torch.cuda.is_available() else "cpu", project=str(project), name=name)
    return run_dir


def evaluate(run_dir: Path, data: str) -> dict:
    """Test-split evaluation: library metrics, per-class AP, cost, and COCO-style size metrics."""
    out = run_dir / "test_metrics.json"
    if out.exists():
        return json.loads(out.read_text())
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    import Modules
    import coco_eval

    Modules.register(verbose=False)
    dev = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(run_dir / "weights" / "best.pt"))
    model.fuse()
    params, gflops = get_num_params(model.model), get_flops(model.model, 640)
    r = model.val(data=str(DATASETS[data]), split="test", imgsz=640, batch=16, device=dev, save_json=True,
                  plots=True, project=str(run_dir.parent), name=f"{run_dir.name}_test", exist_ok=True)
    names = r.names
    train_h = None
    if (run_dir / "results.csv").exists():
        rows = list(csv.DictReader(open(run_dir / "results.csv")))
        k = next((k for k in rows[0] if k.strip() == "time"), None)
        train_h = float(rows[-1][k]) / 3600 if k else None
    m = {"model": run_dir.name, "precision": float(r.box.mp), "recall": float(r.box.mr),
         "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map), "params_M": params / 1e6, "GFLOPs": gflops,
         "inference_ms": r.speed["inference"], "total_ms": sum(r.speed.values()), "FPS": 1000 / sum(r.speed.values()),
         "train_time_h": train_h,
         "ap50_per_class": {names[int(c)]: float(a) for c, a in zip(r.ap_class_index, r.box.ap50)},
         "ap5095_per_class": {names[int(c)]: float(a) for c, a in zip(r.ap_class_index, r.box.ap)}}
    pred = run_dir.parent / f"{run_dir.name}_test" / "predictions.json"
    if pred.exists() and coco_eval.available():
        m.update(coco_eval.coco_metrics(pred, names, DATASETS[data].parent))
    out.write_text(json.dumps(m, indent=2))
    print(f"[{run_dir.name}] test mAP50 {m['mAP50']:.4f}  mAP50-95 {m['mAP50-95']:.4f}")
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=list(DATASETS), default="visdrone")
    ap.add_argument("--exp", nargs="+", default=["tdw"], help="experiment names or 'ablation'")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--project", default=None, help="output folder (default runs/<data>)")
    ap.add_argument("--mem-frac", type=float, default=0.85, help="GPU memory cap, 0 = off")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in EXPERIMENTS.items():
            print(f"{k:14s} batch {v['batch']:2d}  cls_pw {v.get('cls_pw', 0.0)}  {v['cfg'] or 'yolo11n.pt'}  {v['desc']}")
        for k, v in DATASETS.items():
            print(f"{k:9s} {v}  {'ok' if v.exists() else 'missing'}")
        return
    exps = ABLATION if a.exp == ["ablation"] else a.exp
    for x in exps:
        if x not in EXPERIMENTS:
            raise SystemExit(f"unknown experiment: {x}")
    project = Path(a.project) if a.project else HERE / "runs" / a.data
    for x in exps:
        for s in a.seeds:
            evaluate(train(x, a.data, s, project, a.mem_frac or None), a.data)


if __name__ == "__main__":
    main()
