"""Layer-aligned transfer of pre-trained weights.

The layer-type sequences of the source and target models are aligned with difflib, and a layer receives the
source weights if its type and tensor shapes match. Used for the COCO-pre-trained YOLOv11n -> YOLOv11n-P2 and
TDW-YOLO.

Why: Ultralytics `model.load()` matches the state-dict keys by NAME (model.23.cv2...). When layers are inserted,
for example the P2 path, the indices shift and the Detect head would receive no pre-trained weights at all. Here
the layer-type sequences are aligned, the keys are moved to the new indices, and the tensors with matching name
and shape are loaded.

Type "family": a modified block can declare `_family` (e.g. C3k2) so that its sub-layers with matching shapes
(cv1/cv2) are transferred as well. DySample declares the family Upsample, and DetectW the family Detect.
"""

from __future__ import annotations

import difflib

from ultralytics.nn.tasks import load_checkpoint


def _family(m) -> str:
    return getattr(m, "_family", type(m).__name__)


# Channel-preserving add-on layers without a counterpart in the source are skipped during the alignment.
SKIP_FAMILIES = {"EMA", "SimAM", "CoordAtt"}


def aligned_state_dict(src_model, dst_model) -> tuple[dict, int]:
    src_t = [_family(m) for m in src_model.model]
    dst_keep = [i for i, m in enumerate(dst_model.model) if _family(m) not in SKIP_FAMILIES]
    dst_t = [_family(dst_model.model[i]) for i in dst_keep]
    idx = {}
    for a, b, size in difflib.SequenceMatcher(a=src_t, b=dst_t, autojunk=False).get_matching_blocks():
        idx.update({a + k: dst_keep[b + k] for k in range(size)})
    dst_sd = dst_model.state_dict()
    out = {}
    for k, v in src_model.float().state_dict().items():
        parts = k.split(".")
        if parts[0] != "model" or int(parts[1]) not in idx:
            continue
        parts[1] = str(idx[int(parts[1])])
        nk = ".".join(parts)
        if nk in dst_sd and dst_sd[nk].shape == v.shape:
            out[nk] = v
    return out, len(dst_sd)


def load_pretrained(yolo, weights: str = "yolo11n.pt") -> str:
    """Copy the aligned weights into a YOLO(yaml) object so that training starts from them.

    `yolo.ckpt` is filled. Model.train() then builds the trainer model from `self.model`
    (same architecture, so all weights are carried over one to one).
    """
    src, _ = load_checkpoint(weights)
    sd, total = aligned_state_dict(src, yolo.model)
    yolo.model.load_state_dict(sd, strict=False)
    yolo.ckpt = {"model": yolo.model}
    msg = f"[Modules] {weights} -> {len(sd)}/{total} tensor aktarildi (hizali)"
    print(msg)
    return msg
