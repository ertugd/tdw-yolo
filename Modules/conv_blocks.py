"""DySample upsampling layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F




class DySample(nn.Module):
    """DySample+ (Liu et al., ICCV 2023): "lp" style, 4 groups, dynamic scope. Same design as the original.

    Content-aware upsampling instead of nn.Upsample: a 1x1 convolution predicts an offset for each output position,
    and grid_sample samples the input. Only a few thousand parameters in the nano model.
    YAML: [-1, 1, DySample, [2]]  (c1 is added by register()).
    """

    _family = "Upsample"

    def __init__(self, c1, scale=2, groups=4, dyscope=True):
        super().__init__()
        assert c1 % groups == 0, f"DySample: channels ({c1}) must be divisible by groups ({groups})"
        self.scale, self.groups, self.dyscope = scale, groups, dyscope
        out = 2 * groups * scale**2
        self.offset = nn.Conv2d(c1, out, 1)
        nn.init.normal_(self.offset.weight, std=0.001)
        nn.init.zeros_(self.offset.bias)
        if dyscope:
            self.scope = nn.Conv2d(c1, out, 1, bias=False)
            nn.init.zeros_(self.scope.weight)
        h = torch.arange((-scale + 1) / 2, (scale - 1) / 2 + 1) / scale
        init_pos = torch.stack(torch.meshgrid([h, h], indexing="ij")).transpose(1, 2).repeat(1, groups, 1).reshape(1, -1, 1, 1)
        self.register_buffer("init_pos", init_pos)

    def _sample(self, x, offset):
        b, _, h, w = offset.shape
        offset = offset.view(b, 2, -1, h, w)
        ch = torch.arange(h, device=x.device, dtype=x.dtype) + 0.5
        cw = torch.arange(w, device=x.device, dtype=x.dtype) + 0.5
        coords = torch.stack(torch.meshgrid([cw, ch], indexing="ij")).transpose(1, 2).unsqueeze(1).unsqueeze(0)
        norm = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / norm - 1
        coords = (F.pixel_shuffle(coords.reshape(b, -1, h, w), self.scale)
                  .view(b, 2, -1, self.scale * h, self.scale * w).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1))
        return F.grid_sample(x.reshape(b * self.groups, -1, h, w), coords.to(x.dtype), mode="bilinear",
                             align_corners=False, padding_mode="border").view(b, -1, self.scale * h, self.scale * w)

    def forward(self, x):
        if self.dyscope:
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self._sample(x, offset)
