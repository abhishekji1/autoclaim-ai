"""Damage segmentation (YOLO11s-seg trained on CarDD, 6 classes) and overlay drawing."""
from __future__ import annotations

import cv2
import numpy as np

from .models import Instance, load_yolo, segment

DAMAGE_CLASSES = ["dent", "scratch", "crack", "glass_shatter", "broken_lamp", "flat_tyre"]
WEIGHTS = "damage_best.pt"
CONF = 0.25

COLORS = {  # RGB
    "dent": (230, 80, 60),
    "scratch": (250, 190, 40),
    "crack": (170, 70, 220),
    "glass_shatter": (40, 170, 240),
    "broken_lamp": (240, 120, 200),
    "flat_tyre": (60, 200, 120),
}


def available() -> bool:
    return load_yolo(WEIGHTS) is not None


def detect(rgb: np.ndarray, conf: float = CONF) -> list[Instance]:
    return segment(load_yolo(WEIGHTS), rgb, conf=conf)


def draw_overlay(rgb: np.ndarray, items: list[tuple[int, Instance]], alpha: float = 0.45) -> np.ndarray:
    """Blend coloured masks + numbered labels onto a copy of the image. items = [(item_no, instance)]."""
    out = rgb.copy()
    h, w = out.shape[:2]
    thick = max(2, round(max(h, w) / 400))
    font = max(0.5, max(h, w) / 1400)
    for no, inst in items:
        color = COLORS.get(inst.label, (255, 255, 255))
        layer = out.copy()
        layer[inst.mask] = color
        out = cv2.addWeighted(layer, alpha, out, 1 - alpha, 0)
        contours, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, thick)
        x1, y1 = inst.box[0], max(0, inst.box[1])
        text = f"#{no} {inst.label} {inst.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        y_text = max(th + 4, y1)
        cv2.rectangle(out, (x1, y_text - th - 6), (x1 + tw + 6, y_text), color, -1)
        cv2.putText(out, text, (x1 + 3, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick, cv2.LINE_AA)
    return out
