"""Detect head with a wide classification branch (DetectW).

Problem: the Ultralytics Detect head sets the width of the classification branch from the FIRST input
(head.py: c3 = max(ch[0], min(nc, 100))). With a P2 level, the first input is the 32-channel P2 feature, and the
classification branch of ALL levels, P3 to P5 included, drops from 64 to 32 channels. The box branch
(c2 = max(16, ch[0] // 4, 4 * reg_max) = 64) is not affected.

DetectW is the same as Detect, except that c3 is at least C3_MIN = 64. Thus the P2 model keeps the classification
width of the baseline. YAML: [[19, 22, 25, 28], 1, DetectW, [nc]]
"""

from __future__ import annotations

import copy

import torch.nn as nn

from ultralytics.nn.modules import Conv, Detect, DWConv


class DetectW(Detect):
    _family = "Detect"  # matches Detect in the layer-aligned transfer (box branch and same-shape tensors are copied)
    C3_MIN = 64

    def __init__(self, nc: int = 80, reg_max=16, end2end=False, ch: tuple = ()):
        super().__init__(nc, reg_max, end2end, ch)
        c3 = max(self.C3_MIN, ch[0], min(self.nc, 100))
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        if end2end:
            self.one2one_cv3 = copy.deepcopy(self.cv3)
