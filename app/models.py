"""Weight loading + a thin wrapper over Ultralytics YOLO segmentation models.

Weights come from (first hit wins):
  1. AUTOCLAIM_WEIGHTS_DIR (default ./weights) containing damage_best.pt / parts_best.pt
  2. the private Hugging Face model repo AUTOCLAIM_MODEL_REPO, read with the HF_TOKEN secret
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_REPO = os.getenv("AUTOCLAIM_MODEL_REPO", "abhishek-1-gglacc/autoclaim-ai-models")
WEIGHTS_DIR = Path(os.getenv("AUTOCLAIM_WEIGHTS_DIR", "weights"))
IMGSZ = 640

_cache: dict[str, object] = {}
_lock = threading.Lock()


def weights_path(filename: str) -> Path | None:
    local = WEIGHTS_DIR / filename
    if local.exists():
        return local
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(MODEL_REPO, filename, token=os.getenv("HF_TOKEN") or None))
    except Exception as exc:  # missing repo/file/token: the caller decides how to degrade
        log.warning("could not fetch %s from %s: %s", filename, MODEL_REPO, type(exc).__name__)
        return None


def load_yolo(filename: str):
    """Load (once per process) a YOLO model, or return None if its weights are unavailable."""
    with _lock:
        if filename in _cache:
            return _cache[filename]
        path = weights_path(filename)
        model = None
        if path is not None:
            from ultralytics import YOLO

            model = YOLO(str(path), task="segment")
        _cache[filename] = model
        return model


@dataclass
class Instance:
    label: str
    conf: float
    mask: np.ndarray  # bool HxW at the original image size
    box: tuple[int, int, int, int]  # x1, y1, x2, y2

    @property
    def area(self) -> int:
        return int(self.mask.sum())


def segment(model, rgb: np.ndarray, conf: float = 0.25, iou: float = 0.6) -> list[Instance]:
    """Run a YOLO-seg model on an RGB image and return instances with full-resolution boolean masks."""
    if model is None:
        return []
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # ultralytics treats numpy input as BGR
    res = model.predict(bgr, imgsz=IMGSZ, conf=conf, iou=iou, verbose=False, retina_masks=True)[0]
    out: list[Instance] = []
    if res.masks is None:
        return out
    masks = res.masks.data.cpu().numpy()
    for i in range(len(res.boxes)):
        m = masks[i]
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        x1, y1, x2, y2 = (int(v) for v in res.boxes.xyxy[i].tolist())
        out.append(Instance(res.names[int(res.boxes.cls[i])], float(res.boxes.conf[i]), m > 0.5, (x1, y1, x2, y2)))
    return [o for o in out if o.area > 0]
