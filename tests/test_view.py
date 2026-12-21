"""View and left/right rules on synthetic part layouts (offline)."""
from __future__ import annotations

import numpy as np

from app import view
from app.models import Instance

H, W = 400, 800


def box(label, x0, x1, y0=150, y1=300):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return Instance(label, 0.9, m, (x0, y0, x1, y1))


def mirror(insts):
    out = []
    for i in insts:
        x0, y0, x1, y1 = i.box
        out.append(Instance(i.label, i.conf, i.mask[:, ::-1].copy(), (W - x1, y0, W - x0, y1)))
    return out


# car seen from its LEFT side: front of the car at the image left
LEFT_SIDE = [box("Front-wheel", 100, 200, 250, 350), box("Back-wheel", 600, 700, 250, 350),
             box("Fender", 60, 220), box("Front-door", 220, 420), box("Back-door", 420, 600),
             box("Quarter-panel", 600, 740), box("Rocker-panel", 200, 600, 290, 310)]
FRONT = [box("Front-bumper", 150, 650, 260, 340), box("Grille", 300, 500, 200, 260),
         box("Hood", 200, 600, 120, 200), box("Headlight", 160, 280, 190, 240),
         box("Headlight", 520, 640, 190, 240), box("Windshield", 220, 580, 40, 120)]
REAR = [box("Back-bumper", 150, 650, 260, 340), box("Trunk", 220, 580, 150, 250),
        box("Tail-light", 150, 260, 180, 240), box("Tail-light", 540, 650, 180, 240),
        box("Back-windshield", 240, 560, 60, 140)]


def test_side_views_and_mirror():
    vr = view.infer_view(LEFT_SIDE, W, H)
    assert vr.view == "left" and vr.side == "left"
    vr = view.infer_view(mirror(LEFT_SIDE), W, H)
    assert vr.view == "right" and vr.side == "right"
    door = LEFT_SIDE[3]
    assert view.part_side("front_door", door, door, view.infer_view(LEFT_SIDE, W, H)) == "left"


def test_front_view_lamps_are_mirrored():
    vr = view.infer_view(FRONT, W, H)
    assert vr.view == "front" and vr.side == ""
    left_img_lamp, right_img_lamp = FRONT[3], FRONT[4]
    assert view.part_side("headlamp", left_img_lamp, left_img_lamp, vr) == "right"  # image left = car's right
    assert view.part_side("headlamp", right_img_lamp, right_img_lamp, vr) == "left"
    assert view.part_side("front_bumper", FRONT[0], FRONT[0], vr) == ""  # not a two-sided part


def test_rear_view_lamps_not_mirrored():
    vr = view.infer_view(REAR, W, H)
    assert vr.view == "rear"
    assert view.part_side("tail_lamp", REAR[2], REAR[2], vr) == "left"
    assert view.part_side("tail_lamp", REAR[3], REAR[3], vr) == "right"


def test_three_quarter_view():
    # front-left: front face at the image left, left side running to the right
    parts = [box("Front-bumper", 40, 260, 260, 340), box("Grille", 80, 220, 200, 260),
             box("Hood", 60, 300, 120, 200), box("Headlight", 40, 100, 190, 240),
             box("Headlight", 220, 290, 190, 240), box("Front-wheel", 300, 380, 260, 350),
             box("Fender", 280, 400), box("Front-door", 400, 560), box("Back-door", 560, 700),
             box("Back-wheel", 680, 760, 260, 350)]
    vr = view.infer_view(parts, W, H)
    assert vr.view == "front-left" and vr.side == "left"
    assert view.part_side("front_door", parts[7], parts[7], vr) == "left"
    # the lamp at the far image left is the car's right lamp, the one near the side is its left lamp
    assert view.part_side("headlamp", parts[3], parts[3], vr) == "right"
    assert view.part_side("headlamp", parts[4], parts[4], vr) == "left"
    assert view.infer_view(mirror(parts), W, H).view == "front-right"


def test_close_up_and_unknown():
    vr = view.infer_view([box("Front-door", 0, 800, 0, 400)], W, H)
    assert vr.view == "close-up" and vr.side == ""
    d = box("Front-door", 0, 100)
    assert view.part_side("front_door", d, d, vr) == ""


def test_rear_view_with_one_mirror_stays_rear():
    # reviewer case: quarter panels and back wheels at both corners plus one mirror must not become rear-right
    parts = REAR + [box("Quarter-panel", 60, 160), box("Quarter-panel", 640, 740),
                    box("Back-wheel", 80, 150, 300, 380), box("Back-wheel", 650, 720, 300, 380),
                    box("Mirror", 680, 720, 100, 130)]
    vr = view.infer_view(parts, W, H)
    assert vr.view == "rear" and vr.side == ""
    assert view.part_side("quarter_panel", parts[5], parts[5], vr) == "left"   # image left = car's left
    assert view.part_side("quarter_panel", parts[6], parts[6], vr) == "right"


def test_side_view_with_nose_single_headlamp_takes_visible_side():
    # reviewer case: left side plus bumper corner, one headlamp, bonnet and windscreen
    parts = LEFT_SIDE + [box("Front-bumper", 10, 80, 260, 330), box("Headlight", 20, 70, 200, 240),
                         box("Hood", 40, 300, 110, 160), box("Windshield", 200, 380, 60, 120)]
    vr = view.infer_view(parts, W, H)
    assert vr.side == "left"
    lamp = parts[8]
    assert view.part_side("headlamp", lamp, lamp, vr) == "left"
    vr2 = view.infer_view(mirror(parts), W, H)
    lamp2 = mirror(parts)[8]
    assert vr2.side == "right" and view.part_side("headlamp", lamp2, lamp2, vr2) == "right"
