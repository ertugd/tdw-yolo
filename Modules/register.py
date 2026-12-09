"""Makes the custom layers of TDW-YOLO known to the Ultralytics `parse_model`, without changes to site-packages.

Why: `parse_model` computes the channels only for the classes in the sets `base_modules` and `repeat_modules`,
which are defined INSIDE the function. An unknown class falls into the branch `else: c2 = ch[f]` and never gets its
input channels c1.

Solution: the source of `parse_model` is patched at three points and compiled again in the global namespace of the
`tasks` module:
  1. KEEP_MODULES (DySample): new branch, the channels are kept and args = [c1, *args].
  2. DetectW: the same branch as Detect (reg_max, end2end, ch and legacy setting).
If a patch point is not found (for example in another Ultralytics version), an explicit error is raised, so a wrong
model is never built silently. Tested version: 8.4.118.
"""

from __future__ import annotations

import inspect

import ultralytics.nn.modules as ul_modules
import ultralytics.nn.tasks as tasks

from .conv_blocks import DySample
from .heads import DetectW

KEEP_EXTRA = [DySample]
HEAD_EXTRA = [DetectW]

_PATCHED = False


def _replace_once(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise RuntimeError(
            f"parse_model patch failed: the expected code was found {src.count(old)} times.\n"
            f"The Ultralytics version may have changed (tested: 8.4.118).\nCode:\n{old}"
        )
    return src.replace(old, new)


def register(verbose: bool = True) -> None:
    """Call once before a YAML or a checkpoint with the custom layers is loaded."""
    global _PATCHED
    for cls in KEEP_EXTRA + HEAD_EXTRA:  # YAML name -> class
        setattr(tasks, cls.__name__, cls)
        setattr(ul_modules, cls.__name__, cls)
    tasks.KEEP_MODULES = frozenset(KEEP_EXTRA)
    if _PATCHED:
        return
    src = inspect.getsource(tasks.parse_model)
    src = _replace_once(
        src,
        "        else:\n            c2 = ch[f]\n\n        m_ =",
        "        elif m in KEEP_MODULES:\n"
        "            c2 = ch[f]\n"
        "            args = [c2, *args]\n"
        "        else:\n            c2 = ch[f]\n\n        m_ =",
    )
    src = _replace_once(src, "                Detect,\n                WorldDetect,",
                        "                Detect,\n                DetectW,\n                WorldDetect,")
    src = _replace_once(src, "            if m in {Detect, YOLOEDetect,", "            if m in {Detect, DetectW, YOLOEDetect,")
    exec(compile(src, tasks.__file__, "exec"), tasks.__dict__)
    _PATCHED = True
    if verbose:
        print("[Modules] registered: DySample, DetectW")
