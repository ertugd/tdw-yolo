"""Custom layers and helpers of TDW-YOLO (Ultralytics 8.4.118).

Usage:
    import Modules
    Modules.register()                              # once, before YOLO(yaml) or YOLO(best.pt)
    model = YOLO("Modules/cfg/yolo11n-p2-dysample-h64.yaml")
    Modules.load_pretrained(model, "yolo11n.pt")    # layer-aligned transfer of the COCO weights
    model.train(..., cls_pw=0.5)                     # class-frequency weighting

A trained best.pt also needs `import Modules; Modules.register()` before loading, because the pickled classes are
found under `Modules.*`.
"""

from pathlib import Path

from .register import register
from .transfer import load_pretrained

CFG_DIR = Path(__file__).resolve().parent / "cfg"

__all__ = ["register", "load_pretrained", "CFG_DIR"]
