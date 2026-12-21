# Changelog

## 2.1.0 (2026-12-21)

- Deployed V2 on Hugging Face with private pricing and local fallback. V1 remains in the sibling AutoClaimAI_v1 folder and Git history.
- Preserved skipped photo numbers, corrected recalculation after edits and cleared stale report links when inputs change.
- Added report pricing references, repeating headers and a separate evidence section. Filenames use the report ID.

## 2.0.0 (initial local version)

### Photos only, no view entry
- Removed the per-photo view dropdowns. In v1 a wrong choice (for example "rear" for a front-bumper photo)
  went straight into the report. v2 infers the view from the detected parts (`app/view.py`) and shows it
  per photo.
- Each sided part now carries a **left/right** side (doors, fender, quarter panel, rocker panel, ORVM, door
  glass, lamps, wheels). 87 % correct when decided, decided for 88 % of sided parts, on upright Carparts-Seg
  test photos with our parts model (MODEL_CARD.md section 2b). The side is editable.

### Reports: Word and PDF only
- JSON and HTML reports are removed.
- New report form: report for (owner, dealer / workshop, insurer / surveyor), customer name, mobile, email,
  address; registration, variant, fuel, odometer; insurer, policy and claim numbers, incident date, place
  and description; preparer name, organisation and phone. Name and mobile are required; the rest is
  validated when filled in.
- Report layout: header with report number and date, disclaimer, 8 numbered sections (customer, vehicle,
  claim, estimate summary, damage items with price basis, annotated photos, notes, sign-off for preparer and
  customer), page numbers. Sample: `docs/samples/AutoClaim_sample_report.docx` and `.pdf`.
- Report files are removed from the server after 15 minutes.

### Prices for more brands and models
- 60 models across 13 makes with five anchors for segment estimates.
- Optional price list upload (CSV, session only) for dealers and insurers, with a downloadable template.
- `scripts/price_collector.py`: permission-gated collector (registry + robots.txt + crawl delay, JSON-LD
  only). No site checked allows automated collection today; see DATA.md section 6.

### Fixed after an independent review pass
- Space deploy would have crashed: the new data files were missing from the upload list (test added).
- A view sent through the API is ignored; each item's view always comes from its photo's detected view.
- Side rules: one mirror no longer turns a straight rear view into a three-quarter view, and a lone headlamp
  next to the visible bumper corner takes the visible side (left/right accuracy 86.2 % -> 86.9 %).
- Word report no longer fails on control characters; price-list CSV errors are reported instead of crashing.
- Photo captions keep the real photo number when a photo is rejected; parts without sides lose a stray side.
- Report files go to their own temp folder and are purged every 5 minutes and on exit; 60 reports/hour per IP.
- Price collector: redirects refused, robots.txt cached per site and covered by the crawl delay, subdomains
  not covered by a parent's permission, merge checks prices and keeps labour figures.

### Not changed
- The damage and parts models and their weights are the same as v1 (damage mask mAP50 0.736, parts 0.859).
  The model improvements from the research run (`.omni/research/autoclaim-v2/`) are not implemented; they
  need a Kaggle GPU retrain that has not been approved.
