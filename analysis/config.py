"""Paths for the TDW-YOLO analysis. Edit DATA_ROOT or DATA if your dataset folders are elsewhere."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent        # tdw-yolo/analysis
REPO = HERE.parent                            # tdw-yolo/
DATA_ROOT = Path(os.environ.get('TDW_DATA_ROOT', REPO.parents[2]))   # folder that holds VisDrone2019-DET, AITOD, ... (default: two levels above the repository)
DATA = {
    'visdrone': DATA_ROOT / 'VisDrone2019-DET' / 'yolo',
    'aitod': DATA_ROOT / 'AITOD' / 'yolo',
    'aitod_subset': DATA_ROOT / 'AITOD' / 'yolo_test1500',          # make_aitod_subset.py
    'simd': DATA_ROOT / 'SIMD' / 'yolo',
    'dota': DATA_ROOT / 'DOTAv1' / 'yolo',
}
RUNS = REPO / 'runs'          # runs/<dataset>/<exp>_s<seed>/weights/best.pt (train.py)
VAL = HERE / 'val'            # stored test predictions (run_val.py)
OUT = HERE / 'out'            # statistics, Grad-CAM results, figures
os.makedirs(OUT, exist_ok=True)


def weights(tag):
    """'visdrone__tdw_s0' -> runs/visdrone/tdw_s0/weights/best.pt"""
    return RUNS.joinpath(*tag.split('__')) / 'weights' / 'best.pt'
