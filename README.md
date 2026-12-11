# TDW-YOLO: A Width-Preserving Lightweight Detector for Tiny Objects in Remote Sensing Images

![Detections on a VisDrone test image](assets/detections.jpg)

*VisDrone2019-DET test-dev image, confidence ≥ 0.25. Left: ground truth. Middle: YOLOv11n. Right: TDW-YOLO. Green: correct; red: false detection; yellow dashed: missed object. Image from the VisDrone dataset (Zhu et al., 2021).*

TDW-YOLO is a lightweight detector for small and tiny objects in UAV and satellite images. It is based on YOLOv11n (Ultralytics) and adds three parts:

| Part | What it does |
|---|---|
| **T**, tiny-object level | An additional detection level at stride 4 (P2). It gives four times more prediction positions for small objects and uses the shallow stride-4 features. |
| **D**, dynamic upsampling | DySample (Liu et al., ICCV 2023) replaces the nearest-neighbour upsampling in all three top-down steps of the neck. |
| **W**, wide and class-weighted classification | `DetectW` keeps at least 64 channels in the classification branch of every head level. The classification loss is weighted by the inverse class frequency (`cls_pw = 0.5`). |

When a P2 level is added to the standard Ultralytics head, the classification branch width is set from the first head input, which has only 32 channels. This halves the classification capacity of all levels. `DetectW` (`Modules/heads.py`) removes this narrowing.

TDW-YOLO has 2.72 M parameters and 10.7 GFLOPs at 640 × 640 pixels.

## Results

All values are test results in %, as mean ± standard deviation over three seeds. All models start from the COCO-pre-trained YOLOv11n weights.

| Dataset | Model | mAP50 | mAP50–95 | AP_S |
|---|---|---|---|---|
| VisDrone2019-DET test-dev | YOLOv11n | 27.09 ± 0.34 | 15.01 ± 0.20 | 6.23 |
| | YOLOv11n-P2 | 28.40 ± 0.34 | 15.94 ± 0.24 | 7.25 |
| | **TDW-YOLO** | **29.13 ± 0.36** | **16.43 ± 0.11** | **7.57** |
| AI-TOD-v2, without xView | YOLOv11n | 42.11 ± 0.69 | 17.78 ± 0.43 | 16.62 |
| | YOLOv11n-P2 | 43.62 ± 0.86 | 18.94 ± 0.29 | 17.94 |
| | **TDW-YOLO** | **45.45 ± 0.71** | **19.77 ± 0.22** | **18.63** |
| SIMD | YOLOv11n | 80.34 ± 1.10 | 64.22 ± 0.84 | 9.84 |
| | **TDW-YOLO** | 80.09 ± 0.34 | **64.23 ± 0.22** | **12.02** |
| DOTA-v1.0, 640-px crops | YOLOv11n | 66.32 ± 0.50 | 44.11 ± 0.41 | 26.82 |
| | **TDW-YOLO** | **66.71 ± 0.88** | 44.11 ± 0.87 | **29.02** |

Speed on an RTX 4060, VisDrone: YOLOv11n 1.62 ms per image, TDW-YOLO 3.72 ms per image, 174 FPS including pre-processing and NMS.

## Repository structure

```
tdw-yolo/
├── train.py                 # training + test evaluation of all models (baseline, P2, ablation, TDW-YOLO)
├── coco_eval.py             # COCO-style AP/AR by object size (pycocotools)
├── prepare_visdrone.py      # dataset conversion to YOLO format
├── prepare_aitod.py
├── prepare_simd.py
├── prepare_dota.py
├── Modules/
│   ├── heads.py             # DetectW (width-preserving classification head)
│   ├── conv_blocks.py       # DySample
│   ├── register.py          # makes the custom layers known to Ultralytics' parse_model
│   ├── transfer.py          # layer-aligned transfer of the COCO weights
│   └── cfg/
│       ├── yolo11n-p2-dysample-h64.yaml   # TDW-YOLO
│       ├── yolo11n-p2.yaml                # YOLOv11n-P2
│       └── ...                            # ablation variants
├── analysis/                # statistics and figures of the paper
│   ├── config.py            # paths
│   ├── run_val.py           # repeated test evaluation that stores all predictions
│   ├── make_aitod_subset.py # 1,500-image AI-TOD test subset (seed 0)
│   ├── tables.py            # seed-level summary and Welch tests
│   ├── p2_stats.py          # two-level bootstrap, size-group AP, clustered McNemar
│   ├── p2_obj.py            # object-level analysis at cross-fitted operating points
│   ├── gradcam.py, cam_stats.py, fig_cam.py   # Grad-CAM at all head levels
│   ├── qual.py              # detection examples
│   └── fig_arch.py, fig_size.py, fig_class.py
├── runs/                    # trained models of the paper, see below
└── results/paper/           # statistics JSON files of the paper
```

## Trained models

`runs/<dataset>/<model>_s<seed>/` contains `weights/best.pt`, `args.yaml`, `results.csv` and `test_metrics.json` of each run of the paper.

| Dataset | Models | Seeds |
|---|---|---|
| VisDrone, AI-TOD, SIMD, DOTA | `baseline` (YOLOv11n), `p2` (YOLOv11n-P2), `tdw` (**TDW-YOLO**) | 0, 1, 2 |
| VisDrone | ablation: `p2_h64` (T + W), `p2dys_h64` (T + D + W) | 0, 1, 2 |
| VisDrone | ablation: `cls_pw`, `dysample`, `dys_clspw`, `p2_dys_clspw`, `p2cls_h64` | 0 |
| VisDrone | `tdw_lvl`, TDW-YOLO with the level constraint (not adopted) | 0, 1, 2 |

## Installation

Tested with Python 3.12.9, PyTorch 2.13.0 with CUDA 13.0, Ultralytics 8.4.118 and an RTX 4060 with 8 GB.

```bash
pip install -r requirements.txt
```

`Modules/register.py` patches Ultralytics' `parse_model` at runtime. If a patch point is not found in another Ultralytics version, it raises an explicit error instead of building a wrong model.

## Data

By default, the scripts expect the datasets two folders above this repository, for example `data/` when the repository is `data/code/tdw-yolo`. Set the environment variable `TDW_DATA_ROOT` to use another folder.

```
<TDW_DATA_ROOT>/
├── VisDrone2019-DET/raw/VisDrone2019-DET-{train,val,test-dev}.zip
├── AITOD/raw/ ...           # AI-TOD-v2 labels and the AI-TOD images (see prepare_aitod.py)
├── SIMD/raw/ ...
└── DOTAv1/raw/DOTAv1.zip
```

```bash
python prepare_visdrone.py   # train 6,471 / val 548 / test = test-dev 1,610
python prepare_aitod.py --no-xview   # AI-TOD-v2 labels, official train / val / test, without the xView images
python prepare_simd.py       # official training -> train 3,500 / val 500, official validation = test 1,000
python prepare_dota.py       # 640-px crops, official val = test, horizontal boxes
```

Each script writes `<dataset>/yolo/{images,labels}/{train,val,test}` and `data.yaml`. The images are hard-linked, not copied.

## Training and evaluation

```bash
python train.py --list                                         # experiments and dataset paths
python train.py --data visdrone --exp baseline p2 tdw --seeds 0 1 2
python train.py --data aitod    --exp baseline p2 tdw --seeds 0 1 2
python train.py --data simd     --exp baseline p2 tdw --seeds 0 1 2
python train.py --data dota     --exp baseline p2 tdw --seeds 0 1 2
python train.py --data visdrone --exp ablation                 # the ten ablation combinations, seed 0
```

Settings: 100 epochs, 640 × 640 pixels, SGD with a learning rate of 0.01, a batch of 16 for models without P2 and 8 for models with P2, and a nominal batch of 64 by gradient accumulation. Training uses mosaic, which is switched off for the last 10 epochs, and deterministic mode. Each run is written to `runs/<dataset>/<exp>_s<seed>/`. The test metrics are written to `test_metrics.json`, which includes the COCO-style AP and AR by object size. An interrupted run continues when the same command is started again.

The level-constraint variant `tdw_lvl` used an assigner patch of an earlier screening code and is not part of this repository. Its runs are included for completeness.

To load a trained TDW-YOLO checkpoint:

```python
import Modules; Modules.register()
from ultralytics import YOLO
model = YOLO("runs/visdrone/tdw_s0/weights/best.pt")
results = model.predict("image.jpg", imgsz=640, conf=0.25)
```

## Statistical analysis of the paper

```bash
cd analysis
python tables.py                                                  # seed-level summary, Welch tests
python make_aitod_subset.py                                       # AI-TOD test subset, 1,500 images
python run_val.py visdrone visdrone__{baseline,p2,tdw}_s{0,1,2}   # store predictions (bash brace expansion)
python run_val.py aitod_subset aitod__{baseline,p2,tdw}_s{0,1,2}
python p2_stats.py visdrone ; python p2_stats.py aitod             # two-level bootstrap, size-group AP, McNemar
python p2_obj.py visdrone                                         # clustered object-level tests
python gradcam.py visdrone 100 vis visdrone__baseline_s0 visdrone__tdw_s0
python cam_stats.py vis visdrone__baseline_s0 visdrone__tdw_s0
python fig_size.py ; python fig_class.py ; python fig_arch.py
python qual.py visdrone visdrone__baseline_s0 YOLOv11n visdrone__tdw_s0 TDW-YOLO out/qual.pdf 20 130 \
       0000063_08000_d_0000009 0000320_04050_d_0000012 9999952_00000_d_0000245 0000120_04920_d_0000102
```

Results and figures are written to `analysis/out/`. The object-level tests use the image as the independent unit through the clustered McNemar test of Durkalski et al. (2003), because the objects of one image are not independent. In this test, the difference of each image is divided by its number of objects.

## Citation

The paper is under review. The citation will be added after publication.

```
E. Doğruluk, "TDW-YOLO: A Width-Preserving Lightweight Detector for Tiny Objects in Remote Sensing Images,"
submitted to IEEE Transactions on Geoscience and Remote Sensing.
```

## Acknowledgment

This work was supported by the Scientific Research Projects Coordination Unit, BAP, of Istiklal University of Science and Technology under Project Number 2026/2-1.

This code builds on [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0, and on DySample ([tiny-smart/dysample](https://github.com/tiny-smart/dysample)). The datasets are VisDrone2019-DET (Zhu et al., TPAMI 2022), AI-TOD and AI-TOD-v2 (Wang et al., ICPR 2021, Xu et al., ISPRS JPRS 2022), SIMD (Haroon et al., JSTARS 2020) and DOTA (Xia et al., CVPR 2018).
