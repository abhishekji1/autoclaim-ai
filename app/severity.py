"""Rule-based, *indicative* severity rubric: damage type x relative mask area x instance count.

area_frac is the damage mask area divided by the photo area (or, when a part mask is known, by the
part's mask area: see `relative_area`). Thresholds are hand-set for v1 and are not learned or validated.
"""
from __future__ import annotations

SEVERITIES = ["minor", "moderate", "severe"]

# (moderate_at, severe_at) thresholds on relative area, per damage type
AREA_THRESHOLDS = {
    "scratch": (0.15, 0.40),
    "dent": (0.08, 0.25),
    "crack": (0.05, 0.20),
}
# damage types whose severity floor is fixed, whatever the area
FLOOR = {
    "glass_shatter": "severe",  # glass is replaced, structural/visibility risk
    "broken_lamp": "moderate",  # lamp unit is replaced
    "flat_tyre": "moderate",
}


def relative_area(damage_area_px: float, image_area_px: float, part_area_px: float | None = None) -> float:
    """Damage area relative to its part (preferred) or to the whole image."""
    denom = part_area_px if part_area_px and part_area_px > 0 else image_area_px
    return float(min(1.0, damage_area_px / denom)) if denom > 0 else 0.0


def bump(sev: str, steps: int = 1) -> str:
    return SEVERITIES[min(len(SEVERITIES) - 1, SEVERITIES.index(sev) + steps)]


def grade(damage: str, area_frac: float, count_on_part: int = 1) -> str:
    """Return minor / moderate / severe.

    count_on_part: number of damage instances on the same part in the same photo (3 or more bumps one level).
    """
    if damage in FLOOR:
        sev = FLOOR[damage]
        if damage == "broken_lamp" and area_frac >= 0.5:
            sev = "severe"
    else:
        mod, sev_at = AREA_THRESHOLDS.get(damage, (0.10, 0.30))
        sev = "severe" if area_frac >= sev_at else "moderate" if area_frac >= mod else "minor"
    if count_on_part >= 3:
        sev = bump(sev)
    return sev


def default_operation(damage: str, severity: str, part: str) -> str:
    """Suggest repair / paint / replace. The user can override every item in the UI."""
    if part in {"windshield", "rear_windshield", "door_glass", "headlamp", "tail_lamp", "grille", "number_plate"}:
        return "replace"
    if part == "orvm":
        return "paint" if damage == "scratch" and severity == "minor" else "replace"
    if part == "tyre":
        return "repair" if severity == "minor" else "replace"
    if part == "wheel":
        return "repair" if severity != "severe" else "replace"
    if damage in {"glass_shatter", "broken_lamp"}:
        return "replace"
    if damage == "flat_tyre":
        return "replace"
    if damage == "scratch":
        return "paint" if severity != "severe" else "repair"
    if severity == "severe":
        return "replace"
    return "repair"
