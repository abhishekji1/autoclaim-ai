"""End-to-end analysis over the core modules: quality -> damage -> part -> severity -> operation -> price.

Pure functions on in-memory arrays; nothing is written to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import damage, parts, pricing, severity
from . import view as viewmod
from .models import Instance
from .quality import QualityResult, check_quality

MAX_LONG_SIDE = 1600
MAX_PHOTOS = 6

# When no part mask overlaps a damage, a default from the detected view's end of the car (front/rear/side)
# is better than nothing (user can edit).
VIEW_FALLBACK = {
    ("broken_lamp", "front"): "headlamp",
    ("broken_lamp", "rear"): "tail_lamp",
    ("glass_shatter", "front"): "windshield",
    ("glass_shatter", "rear"): "rear_windshield",
    ("glass_shatter", "side"): "door_glass",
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


ITEM_COLUMNS = ["item", "photo", "view", "part", "side", "damage", "severity", "operation",
                "confidence", "min_inr", "max_inr", "price_basis"]


@dataclass
class PhotoResult:
    index: int
    view: str  # inferred from the detected parts (never typed by the user)
    quality: QualityResult
    view_reason: str = ""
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


def view_end(view: str) -> str:
    """front / rear / side component of an inferred view, for the fallback table."""
    if view.startswith("front"):
        return "front"
    if view.startswith("rear"):
        return "rear"
    if view in ("left", "right", "side"):
        return "side"
    return ""


def fallback_part(dmg: str, view: str) -> str:
    end = view_end(view)
    return VIEW_FALLBACK.get((dmg, end)) or VIEW_FALLBACK.get((dmg, None)) or parts.UNKNOWN


def analyze(photos: list[np.ndarray | None], vehicle_model: str, price_list: dict | None = None) -> Analysis:
    """photos: RGB uint8 arrays (the view of each is inferred). Returns per-photo results and priced items."""
    res = Analysis(model_status={"damage_model": damage.available(), "parts_model": parts.available()})
    n = 0
    for idx, rgb in enumerate(photos[:MAX_PHOTOS], start=1):
        if rgb is None:
            continue
        if isinstance(rgb, tuple):  # tolerate old (rgb, view) pairs; the given view is ignored
            rgb = rgb[0]
        q = check_quality(rgb)  # on the original size, so the resolution check is not fooled by downscaling
        rgb = downscale(rgb)
        pr = PhotoResult(idx, "close-up", q)
        res.photos.append(pr)
        if not q.ok:
            continue
        dmg = damage.detect(rgb)
        prt = parts.detect(rgb)
        vr = viewmod.infer_view(prt, rgb.shape[1], rgb.shape[0])
        pr.view, pr.view_reason = vr.view, vr.evidence
        view = vr.view
        assigned = []
        for d in dmg:
            part, ov, pinst = parts.assign_part(d, prt)
            if part == parts.UNKNOWN or ov < 0.2 or not compatible(d.label, part):
                part, pinst = fallback_part(d.label, view), None
            side = viewmod.part_side(part, pinst, d, vr)
            assigned.append((d, part, pinst, side))
        # One item per (damage type, part) in a photo: several instances of the same damage on the same
        # panel are one repair job, so they are merged (mask union) instead of being priced twice.
        # Instances whose part is unknown stay separate, so the user can assign each one.
        groups: dict[tuple, list] = {}
        for k, (d, part, pinst, side) in enumerate(assigned):
            key = (d.label, part, side) if part != parts.UNKNOWN else (d.label, part, side, k)
            groups.setdefault(key, []).append((d, pinst))
        overlay_items = []
        img_area = rgb.shape[0] * rgb.shape[1]
        for key, members in groups.items():
            n += 1
            label, part, side = key[0], key[1], key[2]
            merged = merge_instances([d for d, _ in members])
            pinst = next((p for _, p in members if p is not None), None)
            rel = severity.relative_area(merged.area, img_area, pinst.area if pinst is not None else None)
            sev = severity.grade(label, rel, len(members))
            op = severity.default_operation(label, sev, part)
            res.items.append({
                "item": n, "photo": idx, "view": view, "part": part, "side": side, "damage": label,
                "severity": sev, "operation": op, "confidence": round(merged.conf, 2),
                "relative_area": round(rel, 3), "instances": len(members),
            })
            overlay_items.append((n, merged))
        pr.overlay = damage.draw_overlay(rgb, overlay_items) if overlay_items else rgb
        pr.n_damages = len(overlay_items)
    price_items(res.items, vehicle_model, price_list)
    return res


def merge_instances(insts: list[Instance]) -> Instance:
    if len(insts) == 1:
        return insts[0]
    mask = np.logical_or.reduce([i.mask for i in insts])
    box = (min(i.box[0] for i in insts), min(i.box[1] for i in insts),
           max(i.box[2] for i in insts), max(i.box[3] for i in insts))
    return Instance(insts[0].label, max(i.conf for i in insts), mask, box)


def price_items(items: list[dict], vehicle_model: str, price_list: dict | None = None, *, catalogue=None) -> tuple[int, int]:
    """(Re)price items in place from their current part/operation; returns (total_min, total_max)."""
    if catalogue is None:
        catalogue = pricing.load_catalogue()
    quotes = []
    for it in items:
        q = pricing.quote(vehicle_model, str(it.get("part", "")), str(it.get("operation", "")),
                          catalogue=catalogue, price_list=price_list)
        it["min_inr"], it["max_inr"] = q.min_inr, q.max_inr
        if not q.priced:
            it["price_basis"] = "unpriced: " + q.note
        else:
            it["price_basis"] = q.basis + (f", {q.note}" if q.note else "")
        quotes.append(q)
    return pricing.total(quotes)


VALID = {
    "part": set(parts.PART_CHOICES),
    "damage": set(damage.DAMAGE_CLASSES),
    "severity": set(severity.SEVERITIES),
    "operation": set(pricing.OPERATIONS),
    "side": set(viewmod.SIDES),
}


def validate_item(it: dict) -> list[str]:
    errs = []
    for k, allowed in VALID.items():
        v = it.get(k, "")
        v = "" if v is None or str(v).strip().lower() in ("nan", "none") else str(v).strip()
        if v not in allowed:
            errs.append(f"item {it.get('item')}: {k} '{it.get(k)}' not one of {sorted(allowed)}")
    return errs
