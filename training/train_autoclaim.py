# %% [markdown]
# # AutoClaim AI v1 - training job (Kaggle GPU)
#
# One job, two models, run in sequence:
# 1. **Damage**: YOLO11s-seg on CarDD (6 classes), 640 px, pretrained COCO weights,
#    up to 60 epochs, early stopping (patience 15). Official CarDD train/val/test split
#    (CarDD has no vehicle ID, so a split by vehicle is not possible). `test` is held
#    out and used once, for reporting only.
# 2. **Parts**: YOLO11n-seg on the Humans in the Loop car-parts set (CC0, 21 classes),
#    seeded 80/10/10 random split.
#
# * Datasets attached: `issamjebnouni/cardd`, `humansintheloop/car-parts-and-car-damages`
# * Accelerator: GPU (T4). Expected runtime: about 1.5 to 3 h in total.
# * Internet: on (pip install ultralytics, download pretrained weights).
# * No secrets are used. Outputs: `/kaggle/working/output/`
#   (`damage_best.pt`, `parts_best.pt`, `metrics.json`, `manifest.json`).
#
# Data licensing: see docs/DATA.md in the repo. Ultralytics is AGPL-3.0.

# %%
RUN_ID = "v1-train-01"
ULTRALYTICS_VERSION = "8.4.243"
SEED = 0
DAMAGE_CFG = dict(model="yolo11s-seg.pt", imgsz=640, epochs=60, patience=15, batch=16)
PARTS_CFG = dict(model="yolo11n-seg.pt", imgsz=640, epochs=60, patience=15, batch=16)
SMOKE = False  # builder flips this for a quick end-to-end check
TRAIN_FRACTION = 1.0
if SMOKE:
    DAMAGE_CFG.update(epochs=1); PARTS_CFG.update(epochs=1); TRAIN_FRACTION = 0.05

# %%
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS_VERSION}"], check=True)

# %%
import glob
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

print("ultralytics", ultralytics.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
WORK = Path("/kaggle/working")
OUT = WORK / "output"
OUT.mkdir(parents=True, exist_ok=True)


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


# %% [markdown]
# ## 1. CarDD (COCO polygons) -> YOLO-seg

# %%
DAMAGE_NAMES = ["dent", "scratch", "crack", "glass_shatter", "broken_lamp", "flat_tyre"]
CARDD_CAT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}  # CarDD category id -> our index (same order)

cardd_root = find_one("/kaggle/input/**/train.json").parent
print("CarDD root:", cardd_root)

try:
    from ultralytics.data.converter import merge_multi_segment
except Exception:  # pragma: no cover
    merge_multi_segment = None


def coco_poly_to_yolo(seg, w, h):
    polys = [np.array(p, dtype=np.float64).reshape(-1, 2) for p in seg if len(p) >= 6]
    if not polys:
        return None
    if len(polys) > 1 and merge_multi_segment is not None:
        pts = np.concatenate(merge_multi_segment([p.reshape(-1).tolist() for p in polys]), axis=0)
    else:
        pts = max(polys, key=len)
    pts = pts / np.array([w, h])
    return np.clip(pts, 0, 1).reshape(-1)


def build_cardd(dst: Path):
    counts = {}
    for split in ("train", "val", "test"):
        d = json.load(open(cardd_root / f"{split}.json", encoding="utf-8"))
        imgs = {i["id"]: i for i in d["images"]}
        anns = {}
        for a in d["annotations"]:
            if a.get("iscrowd", 0) or not isinstance(a["segmentation"], list):
                continue
            anns.setdefault(a["image_id"], []).append(a)
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_inst = 0
        for iid, im in imgs.items():
            src = cardd_root / split / im["file_name"]
            if not src.exists():
                continue
            link = dst / "images" / split / im["file_name"]
            if not link.exists():
                os.symlink(src, link)
            lines = []
            for a in anns.get(iid, []):
                p = coco_poly_to_yolo(a["segmentation"], im["width"], im["height"])
                if p is None:
                    continue
                lines.append(f"{CARDD_CAT[a['category_id']]} " + " ".join(f"{v:.6f}" for v in p))
            n_inst += len(lines)
            (dst / "labels" / split / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        counts[split] = {"images": len(imgs), "instances": n_inst}
    yaml = dst / "data.yaml"
    yaml.write_text(
        f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(DAMAGE_NAMES)),
        encoding="utf-8",
    )
    return yaml, counts


damage_yaml, damage_counts = build_cardd(WORK / "cardd_yolo")
print(damage_counts)

# %% [markdown]
# ## 2. Humans in the Loop car parts (Supervisely polygons) -> YOLO-seg
# The folder named "Car damages dataset" in this upload holds the **parts** annotations
# (its meta.json lists 21 part classes); we pick the folder by its meta.json, not its name.

# %%
hitl_parts_meta = None
for m in glob.glob("/kaggle/input/**/meta.json", recursive=True):
    classes = [c["title"] for c in json.load(open(m, encoding="utf-8"))["classes"]]
    if "Front-bumper" in classes:
        hitl_parts_meta, PART_NAMES = Path(m), classes
print("parts meta:", hitl_parts_meta, len(PART_NAMES))


def build_parts(dst: Path, seed=SEED):
    ann_files = sorted(glob.glob(str(hitl_parts_meta.parent / "**" / "ann" / "*.json"), recursive=True))
    rng = random.Random(seed)
    rng.shuffle(ann_files)
    n = len(ann_files)
    splits = {"train": ann_files[: int(0.8 * n)], "val": ann_files[int(0.8 * n): int(0.9 * n)], "test": ann_files[int(0.9 * n):]}
    idx = {c: i for i, c in enumerate(PART_NAMES)}
    counts = {}
    for split, files in splits.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_inst = 0
        for f in files:
            f = Path(f)
            img = f.parent.parent / "img" / f.name[: -len(".json")]
            if not img.exists():
                continue
            d = json.load(open(f, encoding="utf-8"))
            w, h = d["size"]["width"], d["size"]["height"]
            safe = img.name.replace(" ", "_")
            link = dst / "images" / split / safe
            if not link.exists():
                os.symlink(img, link)
            lines = []
            for o in d["objects"]:
                if o.get("geometryType") != "polygon" or o["classTitle"] not in idx:
                    continue
                pts = np.array(o["points"]["exterior"], dtype=np.float64)
                if len(pts) < 3:
                    continue
                pts = np.clip(pts / np.array([w, h]), 0, 1).reshape(-1)
                lines.append(f"{idx[o['classTitle']]} " + " ".join(f"{v:.6f}" for v in pts))
            n_inst += len(lines)
            (dst / "labels" / split / (Path(safe).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        counts[split] = {"images": len(files), "instances": n_inst}
    yaml = dst / "data.yaml"
    yaml.write_text(
        f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(PART_NAMES)),
        encoding="utf-8",
    )
    return yaml, counts


parts_yaml, parts_counts = build_parts(WORK / "parts_yolo")
print(parts_counts)

# %% [markdown]
# ## 3. Train + held-out evaluation

# %%
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def train_eval(tag, cfg, data_yaml, names):
    t0 = time.time()
    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml), imgsz=cfg["imgsz"], epochs=cfg["epochs"], patience=cfg["patience"],
        batch=cfg["batch"], seed=SEED, deterministic=True, project=str(WORK / "runs"), name=tag,
        exist_ok=True, fraction=TRAIN_FRACTION, cache="ram", plots=True, workers=4, verbose=False,
    )
    run_dir = WORK / "runs" / tag
    best = run_dir / "weights" / "best.pt"
    ev = YOLO(str(best)).val(data=str(data_yaml), split="test", imgsz=cfg["imgsz"], batch=cfg["batch"],
                             project=str(WORK / "runs"), name=f"{tag}_test", exist_ok=True, plots=True)
    seg, box = ev.seg, ev.box
    per_class = {}
    for i, c in enumerate(seg.ap_class_index):
        per_class[names[int(c)]] = {"mask_ap50": float(seg.ap50[i]), "mask_ap50_95": float(seg.ap[i]),
                                    "box_ap50": float(box.ap50[i])}
    shutil.copy(best, OUT / f"{tag}_best.pt")
    for extra in ("results.csv", "results.png", "args.yaml"):
        if (run_dir / extra).exists():
            shutil.copy(run_dir / extra, OUT / f"{tag}_{extra}")
    return {
        "model": cfg["model"], "config": cfg, "split": "test (held out)",
        "mask_map50": float(seg.map50), "mask_map50_95": float(seg.map),
        "box_map50": float(box.map50), "per_class": per_class,
        "epochs_run": int(sum(1 for _ in open(run_dir / "results.csv", encoding="utf-8")) - 1),
        "train_minutes": round((time.time() - t0) / 60, 1),
        "weights_sha256": sha256(OUT / f"{tag}_best.pt"), "names": names,
    }


metrics = {"run_id": RUN_ID, "ultralytics": ultralytics.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "data": {"damage": damage_counts, "parts": parts_counts}}
metrics["damage"] = train_eval("damage", DAMAGE_CFG, damage_yaml, DAMAGE_NAMES)
json.dump(metrics, open(OUT / "metrics.json", "w", encoding="utf-8"), indent=2)  # flush after model 1
print(json.dumps(metrics["damage"], indent=2))

# %%
metrics["parts"] = train_eval("parts", PARTS_CFG, parts_yaml, PART_NAMES)
json.dump(metrics, open(OUT / "metrics.json", "w", encoding="utf-8"), indent=2)
print(json.dumps(metrics["parts"], indent=2))

# %%
manifest = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(OUT.iterdir()) if p.is_file()}
json.dump(manifest, open(OUT / "manifest.json", "w", encoding="utf-8"), indent=2)
# keep the notebook output small: drop symlinked dataset trees and run folders
for d in ("cardd_yolo", "parts_yolo", "runs"):
    shutil.rmtree(WORK / d, ignore_errors=True)
print(json.dumps(manifest, indent=2))
