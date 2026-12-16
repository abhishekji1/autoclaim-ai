# V2 backlog

These were deliberately left out of v1. Most of them come from the full research plan in
AutoClaim_AI_Blueprint.docx, which was not in the project folder during the v1 build; this list was
written from the v1 brief.

## Models and experiments
- [ ] Compare Mask R-CNN and Mask2Former against YOLO11-seg on the same frozen split.
- [ ] Run experiments E1 to E6 from the blueprint.
- [ ] Multi-view fusion: merge one damage seen in several photos into a single item.
- [ ] Viewpoint classifier, to check or replace the view the user picks.
- [ ] Make and model recognition (Stanford Cars was reviewed; check its licence).
- [ ] Retrain on a damage dataset with clear terms, or with PIC Lab's consent for CarDD (see docs/DATA.md).
- [ ] Damage classes beyond CarDD's 6: tear, missing part, corrosion, flaking.

## Severity and pricing
- [ ] Learned severity and pricing (CatBoost) trained on assessor-graded and invoiced data.
- [ ] Calibrated prediction intervals instead of summed catalogue ranges.
- [ ] Validate the price catalogue against invoices; add variants, city factors and paint type.

## Product and platform
- [ ] FastAPI + React front-end on the same `app/` core.
- [ ] EC2 serving with weights on S3.
- [ ] Duplicate-photo and fraud checks (perceptual hashing, EXIF/time consistency, reverse image search).
- [ ] Number-plate and face blurring before display and in reports.
- [ ] Surveyor dashboard: review queue, overrides, audit trail.

## Small items noticed in v1
- [ ] Separate front/rear doors and left/right sides in part assignment, using the view.
- [ ] Per-session rate limiting that survives restarts.
