"""Viewpoint and left/right side, inferred from the detected car parts (no user input).

Geometry used (camera outside the car, car upright):
- Looking at a side of the car, its front points to the image LEFT when we see the car's LEFT side,
  and to the image RIGHT when we see its RIGHT side. The same holds for three-quarter views.
- Looking straight at the front, the car's right side is on the image left (mirror image).
  Looking straight at the rear, the car's left side is on the image left.

So a photo's side comes from where the front-of-car parts sit relative to the rear-of-car parts
(front wheel vs back wheel, fender vs quarter panel, front door vs back door, lamps). It is a rule,
not a learned model; when the evidence is weak the side is left blank and the user can set it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Instance

# Which end of the car a part belongs to, along the car's length.
FRONT_END = {"Front-bumper", "Headlight", "Grille", "Hood", "Windshield"}
REAR_END = {"Back-bumper", "Tail-light", "Trunk", "Back-windshield"}
SIDE_PARTS = {"Front-door", "Back-door", "Rocker-panel", "Front-window", "Back-window",
              "Front-wheel", "Back-wheel", "Fender", "Quarter-panel", "Mirror"}
# Parts whose position marks the front or the rear half of the car, seen from any angle.
# Mirrors are not anchors: in a straight front or rear view they stick out on both sides.
FRONT_ANCHOR = {"Front-wheel", "Fender", "Front-door", "Front-window", "Headlight", "Front-bumper"}
REAR_ANCHOR = {"Back-wheel", "Quarter-panel", "Back-door", "Back-window", "Tail-light", "Back-bumper"}
# Each end needs at least one of these (parts on the car's side plane) before a side is called, so a straight
# front or rear view with a stray lamp or bumper corner is not mistaken for a three-quarter view.
FRONT_PLANE = {"Front-wheel", "Fender", "Front-door", "Front-window"}
REAR_PLANE = {"Back-wheel", "Quarter-panel", "Back-door", "Back-window"}

VIEWS = ["front", "rear", "left", "right", "front-left", "front-right", "rear-left", "rear-right",
         "side", "close-up"]
SIDES = ["", "left", "right"]
# Catalogue parts that exist on both sides of the car, so a side is worth reporting.
SIDED_PARTS = {"front_door", "rear_door", "fender", "quarter_panel", "rocker_panel", "orvm",
               "door_glass", "headlamp", "tail_lamp", "wheel", "tyre"}

# The middle of the front face and of the rear face (lamps and mirrors are placed relative to them).
# Bumper and grille first; bonnet / windscreen / boot only when neither is seen (they sit further back and
# pull the centre towards the far side in three-quarter views).
FRONT_FACE = {"Front-bumper", "Grille"}
REAR_FACE = {"Back-bumper"}
FRONT_FACE_FALLBACK = {"Hood", "Windshield"}
REAR_FACE_FALLBACK = {"Trunk", "Back-windshield"}

MIN_PARTS = 2           # fewer detected parts than this: treat the photo as a close-up
MIN_COVER = 0.04        # parts must cover at least this fraction of the photo
END_SHARE = 0.25        # share of part evidence needed to call an end (front/rear) visible
SIDE_SHARE = 0.25       # share needed to call a side visible
MIN_DX = 0.06           # front/rear anchors must be at least this far apart (fraction of width)
LAMP_AMBIG = 0.05       # a lone lamp this close to the face centre (fraction of the car's width) takes the
                        # visible side in a three-quarter view; farther away, the mirror rule decides


@dataclass
class ViewResult:
    view: str            # one of VIEWS
    side: str            # "left", "right" or "" (unknown / not applicable)
    end: str             # "front", "rear" or ""
    centre_x: float      # car centre in pixels (for per-part sides in straight front/rear views)
    evidence: str        # short human-readable reason
    front_face_x: float | None = None  # centre of bumper/grille/bonnet/windscreen, when visible
    rear_face_x: float | None = None   # centre of rear bumper/boot/rear windscreen, when visible
    n_headlamps: int = 0
    n_taillamps: int = 0
    car_width: float = 0.0             # extent of all detected parts, pixels


def _cx(inst: Instance) -> float:
    ys, xs = np.nonzero(inst.mask)
    return float(xs.mean()) if xs.size else (inst.box[0] + inst.box[2]) / 2


def infer_view(parts: list[Instance], width: int, height: int) -> ViewResult:
    img_area = float(max(1, width * height))
    if len(parts) < MIN_PARTS or sum(p.area for p in parts) / img_area < MIN_COVER:
        return ViewResult("close-up", "", "", width / 2, f"{len(parts)} part(s) detected: too few to tell the view")

    w = {p_id: p.area * p.conf for p_id, p in enumerate(parts)}
    total = sum(w.values()) or 1.0
    front = sum(w[i] for i, p in enumerate(parts) if p.label in FRONT_END) / total
    rear = sum(w[i] for i, p in enumerate(parts) if p.label in REAR_END) / total
    side_share = sum(w[i] for i, p in enumerate(parts) if p.label in SIDE_PARTS) / total

    end = ""
    if max(front, rear) >= END_SHARE:
        end = "front" if front >= rear else "rear"

    fa = [(w[i], _cx(p)) for i, p in enumerate(parts) if p.label in FRONT_ANCHOR]
    ra = [(w[i], _cx(p)) for i, p in enumerate(parts) if p.label in REAR_ANCHOR]
    side, why = "", ""
    plane_ok = (any(p.label in FRONT_PLANE for p in parts) and any(p.label in REAR_PLANE for p in parts))
    if fa and ra and plane_ok and side_share >= SIDE_SHARE / 2:
        fx = sum(a * x for a, x in fa) / sum(a for a, _ in fa)
        rx = sum(a * x for a, x in ra) / sum(a for a, _ in ra)
        if abs(fx - rx) >= MIN_DX * width:
            side = "left" if fx < rx else "right"
            why = f"front-of-car parts at x={fx:.0f}, rear-of-car parts at x={rx:.0f}"

    boxes = np.array([p.box for p in parts], float)
    centre = float((boxes[:, 0].min() + boxes[:, 2].max()) / 2)
    ffx = _face_x(parts, w, FRONT_FACE) or _face_x(parts, w, FRONT_FACE_FALLBACK)
    rfx = _face_x(parts, w, REAR_FACE) or _face_x(parts, w, REAR_FACE_FALLBACK)
    n_head = sum(p.label == "Headlight" for p in parts)
    n_tail = sum(p.label == "Tail-light" for p in parts)

    if side and side_share >= SIDE_SHARE:
        view = f"{end}-{side}" if end else side
    elif side and end:
        view = f"{end}-{side}"
    elif side_share >= SIDE_SHARE and not end:
        view, side = "side", ""
        why = "side panels visible, but not enough front/rear parts to tell which side"
    elif end:
        view, side = end, ""
        why = why or f"{end} parts dominate ({max(front, rear):.0%} of part evidence)"
    else:
        view, side = "close-up", ""
        why = "no clear front, rear or side parts"
    return ViewResult(view, side, end if view not in ("left", "right", "side") else "", centre,
                      why or f"{view} view", ffx, rfx, n_head, n_tail,
                      float(boxes[:, 2].max() - boxes[:, 0].min()))


def _face_x(parts: list[Instance], w: dict, labels: set[str]) -> float | None:
    f = [(w[i], _cx(p)) for i, p in enumerate(parts) if p.label in labels]
    return sum(a * x for a, x in f) / sum(a for a, _ in f) if f else None


def _mirror_rule(x: float, ref: float, facing: str) -> str:
    """Side of a point seen on the car's front face (mirror image) or rear face."""
    image_left = x < ref
    if facing == "front":
        return "right" if image_left else "left"
    return "left" if image_left else "right"


def part_side(part_key: str, part_inst: Instance | None, damage_inst: Instance, vr: ViewResult) -> str:
    """Left/right for one damaged part, or "" when it is not a two-sided part or cannot be told.

    - Headlamps and front mirrors: position against the front face's centre (mirror rule), in any view
      that shows the front face. This also handles three-quarter views, where both lamps can be visible.
    - Tail lamps: position against the rear face's centre.
    - Side panels, doors, wheels: the visible side in side and three-quarter views; in straight
      front/rear views, position against the car's centre.
    """
    if part_key not in SIDED_PARTS:
        return ""
    x = _cx(part_inst) if part_inst is not None else _cx(damage_inst)
    front_visible = vr.view.startswith("front") and vr.front_face_x is not None
    rear_visible = vr.view.startswith("rear") and vr.rear_face_x is not None
    # A lone lamp in a three-quarter view, sitting about where the face centre is (only the corner of the
    # face is visible), is the near lamp: it takes the visible side.
    three_quarter = "-" in vr.view and bool(vr.side)
    near = LAMP_AMBIG * vr.car_width
    if (part_key == "headlamp" and three_quarter and vr.n_headlamps == 1
            and (vr.front_face_x is None or abs(x - vr.front_face_x) < near)):
        return vr.side
    if (part_key == "tail_lamp" and three_quarter and vr.n_taillamps == 1
            and (vr.rear_face_x is None or abs(x - vr.rear_face_x) < near)):
        return vr.side
    if part_key == "headlamp" and vr.front_face_x is not None and vr.view not in ("left", "right", "side"):
        return _mirror_rule(x, vr.front_face_x, "front")
    if part_key == "tail_lamp" and vr.rear_face_x is not None and vr.view not in ("left", "right", "side"):
        return _mirror_rule(x, vr.rear_face_x, "rear")
    if part_key == "orvm" and vr.view in ("front", "rear"):
        ref = vr.front_face_x if front_visible else vr.rear_face_x if rear_visible else vr.centre_x
        return _mirror_rule(x, ref, vr.view)
    if vr.side:  # side and three-quarter views: the visible side
        return vr.side
    if vr.view in ("front", "rear"):
        return _mirror_rule(x, vr.centre_x, vr.view)
    return ""
