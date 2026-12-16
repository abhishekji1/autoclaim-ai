"""Car-part segmentation (YOLO11n-seg, Humans in the Loop CC0 parts set) and damage-to-part assignment.

Each damage is assigned to the part whose mask overlaps it most. If the parts model is unavailable or
nothing overlaps, the part is "unknown" and the user picks it from the dropdown in the UI.
"""
from __future__ import annotations

import numpy as np

from .models import Instance, load_yolo, segment

WEIGHTS = "parts_best.pt"
CONF = 0.30
UNKNOWN = "unknown"

# Parts-model class -> catalogue part key
CLASS_TO_PART = {
    "Front-bumper": "front_bumper",
    "Back-bumper": "rear_bumper",
    "Hood": "bonnet",
    "Front-door": "front_door",
    "Back-door": "rear_door",
    "Fender": "fender",
    "Quarter-panel": "quarter_panel",
    "Trunk": "boot_lid",
    "Roof": "roof",
    "Rocker-panel": "rocker_panel",
    "Grille": "grille",
    "Headlight": "headlamp",
    "Tail-light": "tail_lamp",
    "Windshield": "windshield",
    "Back-windshield": "rear_windshield",
    "Front-window": "door_glass",
    "Back-window": "door_glass",
    "Mirror": "orvm",
    "Front-wheel": "wheel",
    "Back-wheel": "wheel",
    "License-plate": "number_plate",
}

PARTS = sorted(set(CLASS_TO_PART.values()) | {"tyre"})
PART_CHOICES = PARTS + [UNKNOWN]


def available() -> bool:
    return load_yolo(WEIGHTS) is not None


def detect(rgb: np.ndarray, conf: float = CONF) -> list[Instance]:
    return segment(load_yolo(WEIGHTS), rgb, conf=conf)


def assign_part(damage: Instance, parts: list[Instance]) -> tuple[str, float, Instance | None]:
    """Return (part_key, overlap_fraction_of_damage, part_instance) for the largest mask overlap."""
    best, best_ov, best_inst = UNKNOWN, 0.0, None
    d_area = damage.area
    if d_area == 0:
        return best, 0.0, None
    for p in parts:
        ov = int(np.logical_and(damage.mask, p.mask).sum())
        if ov > best_ov:
            best, best_ov, best_inst = CLASS_TO_PART.get(p.label, UNKNOWN), ov, p
    frac = best_ov / d_area
    if best_inst is None:
        return UNKNOWN, 0.0, None
    part = best
    if damage.label == "flat_tyre" and part == "wheel":
        part = "tyre"
    return part, float(frac), best_inst
