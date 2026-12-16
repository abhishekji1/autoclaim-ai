"""End-to-end analysis over the core modules: quality -> damage -> part -> severity -> operation -> price.

Pure functions on in-memory arrays; nothing is written to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import damage, parts, pricing, severity
from .models import Instance
from .quality import QualityResult, check_quality

MAX_LONG_SIDE = 1600
MAX_PHOTOS = 6

# When no part mask overlaps a damage, a view-based default is better than nothing (user can edit).
VIEW_FALLBACK = {
    ("broken_lamp", "front"): "headlamp",
    ("broken_lamp", "rear"): "tail_lamp",
    ("glass_shatter", "front"): "windshield",
    ("glass_shatter", "rear"): "rear_windshield",
    ("glass_shatter", "left"): "door_glass",
    ("glass_shatter", "right"): "door_glass",
    ("flat_tyre", None): "tyre",
}

# Damage types that only make sense on certain parts; an incompatible mask overlap falls back to the view.
COMPATIBLE_PARTS = {
    "flat_tyre": {"tyre"},
    "broken_lamp": {"headlamp", "tail_lamp"},
    "glass_shatter": {"windshield", "rear_windshield", "door_glass", "orvm", "headlamp", "tail_lamp"},
}


def compatible(dmg: str, part: str) -> bool:
    allowed = COMPATIBLE_PARTS.get(dmg)
    if allowed is not None:
        return part in allowed
    return part != "tyre"


ITEM_COLUMNS = ["item", "photo", "view", "part", "damage", "severity", "operation",
                "confidence", "min_inr", "max_inr", "price_basis"]


@dataclass
class PhotoResult:
    index: int
    view: str
    quality: QualityResult
    overlay: np.ndarray | None = None
    n_damages: int = 0


@dataclass
class Analysis:
    photos: list[PhotoResult] = field(default_factory=list)
    items: list[dict] = field(default_factory=list)
    model_status: dict = field(default_factory=dict)


def downscale(rgb: np.ndarray, max_side: int = MAX_LONG_SIDE) -> np.ndarray:
    import cv2

    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return rgb
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def fallback_part(dmg: str, view: str) -> str:
    return VIEW_FALLBACK.get((dmg, view)) or VIEW_FALLBACK.get((dmg, None)) or parts.UNKNOWN


def analyze(photos: list[tuple[np.ndarray, str]], vehicle_model: str) -> Analysis:
    """photos: [(rgb uint8 array, view)]. Returns per-photo results and priced damage items."""
    res = Analysis(model_status={"damage_model": damage.available(), "parts_model": parts.available()})
    n = 0
    for idx, (rgb, view) in enumerate(photos[:MAX_PHOTOS], start=1):
        q = check_quality(rgb)  # on the original size, so the resolution check is not fooled by downscaling
        rgb = downscale(rgb)
        pr = PhotoResult(idx, view, q)
        res.photos.append(pr)
        if not q.ok:
            continue
        dmg = damage.detect(rgb)
        prt = parts.detect(rgb) if dmg else []
        assigned = []
        for d in dmg:
            part, ov, pinst = parts.assign_part(d, prt)
            if part == parts.UNKNOWN or ov < 0.2 or not compatible(d.label, part):
                part, pinst = fallback_part(d.label, view), None
            assigned.append((d, part, pinst))
        # One item per (damage type, part) in a photo: several instances of the same damage on the same
        # panel are one repair job, so they are merged (mask union) instead of being priced twice.
        # Instances whose part is unknown stay separate, so the user can assign each one.
        groups: dict[tuple, list] = {}
        for k, (d, part, pinst) in enumerate(assigned):
            key = (d.label, part) if part != parts.UNKNOWN else (d.label, part, k)
            groups.setdefault(key, []).append((d, pinst))
        overlay_items = []
        img_area = rgb.shape[0] * rgb.shape[1]
        for key, members in groups.items():
            n += 1
            label, part = key[0], key[1]
            merged = merge_instances([d for d, _ in members])
            pinst = next((p for _, p in members if p is not None), None)
            rel = severity.relative_area(merged.area, img_area, pinst.area if pinst is not None else None)
            sev = severity.grade(label, rel, len(members))
            op = severity.default_operation(label, sev, part)
            res.items.append({
                "item": n, "photo": idx, "view": view, "part": part, "damage": label,
                "severity": sev, "operation": op, "confidence": round(merged.conf, 2),
                "relative_area": round(rel, 3), "instances": len(members),
            })
            overlay_items.append((n, merged))
        pr.overlay = damage.draw_overlay(rgb, overlay_items) if overlay_items else rgb
        pr.n_damages = len(overlay_items)
    price_items(res.items, vehicle_model)
    return res


def merge_instances(insts: list[Instance]) -> Instance:
    if len(insts) == 1:
        return insts[0]
    mask = np.logical_or.reduce([i.mask for i in insts])
    box = (min(i.box[0] for i in insts), min(i.box[1] for i in insts),
           max(i.box[2] for i in insts), max(i.box[3] for i in insts))
    return Instance(insts[0].label, max(i.conf for i in insts), mask, box)


def price_items(items: list[dict], vehicle_model: str) -> tuple[int, int]:
    """(Re)price items in place from their current part/operation; returns (total_min, total_max)."""
    quotes = []
    for it in items:
        q = pricing.quote(vehicle_model, str(it.get("part", "")), str(it.get("operation", "")))
        it["min_inr"], it["max_inr"] = q.min_inr, q.max_inr
        if not q.priced:
            it["price_basis"] = "unpriced: " + q.note
        else:
            it["price_basis"] = ("sourced" if q.sourced else "assumption") + (f", {q.note}" if q.note else "")
        quotes.append(q)
    return pricing.total(quotes)


VALID = {
    "part": set(parts.PART_CHOICES),
    "damage": set(damage.DAMAGE_CLASSES),
    "severity": set(severity.SEVERITIES),
    "operation": set(pricing.OPERATIONS),
}


def validate_item(it: dict) -> list[str]:
    errs = []
    for k, allowed in VALID.items():
        if str(it.get(k, "")).strip() not in allowed:
            errs.append(f"item {it.get('item')}: {k} '{it.get(k)}' not one of {sorted(allowed)}")
    return errs
