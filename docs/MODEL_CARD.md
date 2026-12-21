# Model card: AutoClaim AI v2 (same trained models as v1)

Training run `v1-train-01`: Kaggle notebook `kabhishekk1/autoclaim-ai-train`, version 1, on one Tesla T4,
finished 2026-12-16 22:55 UTC, with Ultralytics 8.4.243 and torch 2.11.0+cu130.
Weights are in the private HF repo `abhishek-1-gglacc/autoclaim-ai-models`, together with `metrics.json`,
`manifest.json`, the per-epoch `*_results.csv` and the `*_args.yaml` files.

| File | SHA-256 |
|---|---|
| damage_best.pt (20.5 MB) | `fc89fd1b68ba7d2377aaca2f074dda7bc469fda952bbe71ff5fd3070b8b365d3` |
| parts_best.pt (6.0 MB) | `b3cc95b21ed141b1be9a74c29813a9d6b0f150a936816c93b8b20e4eaa73c60c` |

## 1. Damage model: YOLO11s-seg on CarDD

- **Setup:** 6 classes; COCO-pretrained `yolo11s-seg.pt`; 640 px; batch 16; seed 0.
- **Epochs:** up to 60, with early stopping at patience 15. All 60 ran in 59.8 min. Early stopping never triggered, and the best validation epoch was 54 (validation mask mAP50 0.739), so longer training might still gain a little.
- **Split:** official CarDD split, train 2,816 and val 810. **Test: 374 images, 785 instances, held out** and evaluated once with the best checkpoint.

**Held-out test results (CarDD test split):**

| Metric | Value |
|---|---|
| **Mask mAP50** | **0.736** (target ≥ 0.5: **met**) |
| Mask mAP50-95 | 0.550 |
| Box mAP50 | 0.737 |

| Class | Mask AP50 | Mask AP50-95 | Box AP50 |
|---|---|---|---|
| dent | 0.644 | 0.329 | 0.627 |
| scratch | 0.583 | 0.277 | 0.610 |
| crack | **0.493** (below 0.5) | 0.226 | 0.492 |
| glass_shatter | 0.994 | 0.909 | 0.994 |
| broken_lamp | 0.851 | 0.735 | 0.847 |
| flat_tyre | 0.851 | 0.826 | 0.851 |

**What the numbers mean:** the 0.5 target is met overall, but **crack misses it (0.493)**, and dent and scratch are
much weaker than glass, lamp and tyre damage. These are scores on CarDD's own test split, which is drawn from
the same source as its training data. They are **not** an estimate of accuracy on Indian claim photos.

**Qualitative check on photos the model never saw** (two CC0 Humans in the Loop images and three TQVCD images, 2026-12-17):
- **Front-end crash (`tests/fixtures/hitl_cc0_101.jpg`):** the broken headlamp was found (0.77). The crushed and torn bumper came out as "scratch", because CarDD has no tear or crush class. The bonnet buckle was missed.
- **TQVCD front-breakage photo:** broken lamp, plus scratch and crack on the bumper.
- **TQVCD front-crushed photo:** dent on the bumper.
- **TQVCD rear-breakage photo:** only a minor scratch, so the damage is under-called.

## 2. Parts model: YOLO11n-seg on Humans in the Loop car parts (CC0)

- **Setup:** 21 classes; COCO-pretrained `yolo11n-seg.pt`; 640 px; batch 16; 60 epochs in 18.1 min, best validation epoch 40.
- **Split:** seeded random 80/10/10, i.e. 798 / 100 / 100 images. **Test: 100 images, 1,562 instances, held out.**
- **Caveat:** with no vehicle ID, near-duplicate photos can span splits, so these scores may be optimistic.

| Metric | Value |
|---|---|
| **Mask mAP50** | **0.859** |
| Mask mAP50-95 | 0.553 |
| Box mAP50 | 0.880 |

Per class (mask AP50): Front-wheel 0.975, Back-windshield 0.963, Windshield 0.960, Front-bumper 0.951, Back-wheel 0.949, Back-window 0.937,
Hood 0.915, Back-door 0.911, Front-door 0.903, Back-bumper 0.901, Fender 0.875, Mirror 0.871, Headlight 0.863,
Front-window 0.853, Rocker-panel 0.845, Quarter-panel 0.817, Roof 0.807, Grille 0.795, Tail-light 0.697, License-plate 0.668, **Trunk 0.582**.

## 2b. View and left/right side (v2, no extra model)

v2 no longer asks the user for the view. `app/view.py` works out each photo's view (front, rear, left,
right, the four three-quarter views, side or close-up) from where the parts model finds front-of-car and
rear-of-car parts, and the left/right side of each sided part (doors, fender, quarter panel, ORVM, lamps,
wheels) from geometry: in a side or three-quarter view, the car's front at image-left means its left side
is visible; in a front view image-left is the car's right; in a rear view image-left is the car's left.
Lamps and mirrors in front or rear views are placed against the centre of the front or rear face.

Evaluated on the Carparts-Seg test split (CC BY 4.0, which has left/right labels), sided parts only,
by `scripts/eval_side.py` (`docs/eval/side_eval.json`). "Upright" drops copies of photos that the dataset
rotated by 90°; real phone photos are upright.

| Parts input | Photos | Instances | Coverage (side decided) | Accuracy when decided |
|---|---|---|---|---|
| Ground-truth part masks | upright | 562 | 100 % | **93.6 %** |
| Our parts model (YOLO11n-seg) | upright | 562 | 88.4 % | **86.9 %** |
| Ground-truth part masks | all, incl. rotated | 1,091 | 95.1 % | 76.6 % |
| Our parts model | all, incl. rotated | 1,091 | 65.7 % | 82.0 % |

A side is called only when parts on the car's side plane (wheels, fender or quarter panel, doors, windows) are seen at both ends, so a straight front or rear view with one stray mirror is not mistaken for a three-quarter view; this costs 0.7 points of coverage. When the side cannot be decided it is left blank and the user can set it. Most errors are on headlamps and
ORVMs in straight front views, where the mirror rule depends on the face centre.

## 3. Intended use
This is a non-commercial demo. It gives an indicative damage overview and a cost range for 60 Indian-market models with partial direct coverage and five segment anchors,
and the user is expected to edit the result. **It is not for claim decisions,** fraud screening or repair quotations.
See LIMITATIONS.md and DATA.md, which covers the CarDD terms the owner accepted and the AGPL-3.0 licence.

## 4. Inference settings (app)
- Damage confidence 0.25, parts confidence 0.30, IoU 0.6, 640 px, CPU, retina masks.
- Same-type damage on the same part in one photo is merged into one item.
- A damage needs at least 20 % mask overlap and a plausible part type to take that part; otherwise the part comes from the detected view (v2: inferred, not typed in).

## 5. Reproduce
```bash
python training/build_notebook.py && kaggle kernels push -p training/_kernel --accelerator NvidiaTeslaT4
```
