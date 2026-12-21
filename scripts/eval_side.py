"""Measure the left/right rule (app/view.py) on the Carparts-Seg test split (CC BY 4.0, G. Russo / Ultralytics).

Carparts-Seg labels doors, lights and mirrors with their side (front_left_door, back_right_light, left_mirror...).
For every such ground-truth instance we ask the app which side it is on, as if a damage sat on that part:

  gt-parts : the view is inferred from the ground-truth parts (an upper bound for the rule itself)
  model    : the view is inferred from the app's own parts model (what the app really does)

Usage:  python scripts/eval_side.py <carparts-seg folder with images/test and labels/test> [--mode both] [--out file.json]
The dataset is not stored in this repo; download it from
https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import view  # noqa: E402
from app.models import Instance  # noqa: E402

NAMES = ["back_bumper", "back_door", "back_glass", "back_left_door", "back_left_light", "back_light",
         "back_right_door", "back_right_light", "front_bumper", "front_door", "front_glass", "front_left_door",
         "front_left_light", "front_light", "front_right_door", "front_right_light", "hood", "left_mirror",
         "object", "right_mirror", "tailgate", "trunk", "wheel"]
# Carparts-Seg class -> (label the app's parts model uses, catalogue part, ground-truth side)
MAP = {
    "back_bumper": ("Back-bumper", "rear_bumper", ""), "back_door": ("Back-door", "rear_door", ""),
    "back_glass": ("Back-windshield", "rear_windshield", ""),
    "back_left_door": ("Back-door", "rear_door", "left"), "back_right_door": ("Back-door", "rear_door", "right"),
    "back_left_light": ("Tail-light", "tail_lamp", "left"), "back_right_light": ("Tail-light", "tail_lamp", "right"),
    "back_light": ("Tail-light", "tail_lamp", ""), "front_bumper": ("Front-bumper", "front_bumper", ""),
    "front_door": ("Front-door", "front_door", ""), "front_glass": ("Windshield", "windshield", ""),
    "front_left_door": ("Front-door", "front_door", "left"), "front_right_door": ("Front-door", "front_door", "right"),
    "front_left_light": ("Headlight", "headlamp", "left"), "front_right_light": ("Headlight", "headlamp", "right"),
    "front_light": ("Headlight", "headlamp", ""), "hood": ("Hood", "bonnet", ""),
    "left_mirror": ("Mirror", "orvm", "left"), "right_mirror": ("Mirror", "orvm", "right"),
    "tailgate": ("Trunk", "boot_lid", ""), "trunk": ("Trunk", "boot_lid", ""), "wheel": (None, "wheel", ""),
}


def read_labels(path: Path, w: int, h: int) -> list[tuple[str, np.ndarray]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        name = NAMES[int(v[0])]
        pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        if m.any():
            out.append((name, m.astype(bool)))
    return out


def inst(label: str, mask: np.ndarray) -> Instance:
    ys, xs = np.nonzero(mask)
    return Instance(label, 1.0, mask, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))


def upright(gt: list[tuple[str, np.ndarray]]) -> bool:
    """True when the car stands upright: wheels below the body (the set includes 90-degree rotated copies)."""
    def c(m):
        ys, xs = np.nonzero(m)
        return xs.mean(), ys.mean()
    allm = np.logical_or.reduce([m for _, m in gt])
    cx, cy = c(allm)
    wheels = [m for n, m in gt if n == "wheel"]
    glass = [m for n, m in gt if n in ("front_glass", "back_glass")]
    if wheels:
        wx, wy = c(np.logical_or.reduce(wheels))
        return wy - cy > 0 and abs(wy - cy) > abs(wx - cx)
    if glass:
        gx, gy = c(np.logical_or.reduce(glass))
        return cy - gy > 0 and abs(gy - cy) > abs(gx - cx)
    return False


def _summary(s: Counter, prefix: str) -> dict:
    c, w, a = s[prefix + "correct"], s[prefix + "wrong"], s[prefix + "abstain"]
    n = c + w + a
    return {"instances": n, "coverage": round((c + w) / n, 3) if n else None,
            "accuracy_when_decided": round(c / (c + w), 3) if c + w else None, "correct": c, "wrong": w, "abstain": a}


def evaluate(root: Path, modes: list[str]) -> dict:
    model_parts = None
    if "model" in modes:
        from app import parts as parts_mod
        if not parts_mod.available():
            sys.exit("parts weights not found (put parts_best.pt in ./weights)")
        model_parts = parts_mod
    stats = {m: Counter() for m in modes}
    per_part = {m: Counter() for m in modes}
    views = {m: Counter() for m in modes}
    imgs = sorted((root / "images" / "test").glob("*.*"))
    for img_path in imgs:
        lab = root / "labels" / "test" / (img_path.stem + ".txt")
        if not lab.exists():
            continue
        rgb = np.array(Image.open(img_path).convert("RGB"))
        h, w = rgb.shape[:2]
        gt = read_labels(lab, w, h)
        sided = [(n, m) for n, m in gt if MAP[n][2]]
        if not sided:
            continue
        up = upright(gt)
        for mode in modes:
            if mode == "gt-parts":
                pseudo = [inst(MAP[n][0], m) for n, m in gt if MAP[n][0]]
            else:
                pseudo = model_parts.detect(rgb)
            vr = view.infer_view(pseudo, w, h)
            views[mode][vr.view] += 1
            for n, m in sided:
                _, part, truth = MAP[n]
                gi = inst(MAP[n][0], m)
                pred = view.part_side(part, gi, gi, vr)
                key = "abstain" if not pred else ("correct" if pred == truth else "wrong")
                stats[mode][key] += 1
                per_part[mode][(part, key)] += 1
                if up:
                    stats[mode]["up_" + key] += 1
    result = {}
    for mode in modes:
        s = stats[mode]
        result[mode] = {
            "all_images": _summary(s, ""),
            "upright_only": _summary(s, "up_"),
            "views": dict(views[mode]),
            "per_part": {f"{p}:{k}": v for (p, k), v in sorted(per_part[mode].items())},
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--mode", choices=["gt-parts", "model", "both"], default="both")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    modes = ["gt-parts", "model"] if a.mode == "both" else [a.mode]
    res = evaluate(a.root, modes)
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.out:
        a.out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
