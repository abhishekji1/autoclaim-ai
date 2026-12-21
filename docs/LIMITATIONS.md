# Limitations (v2)

AutoClaim AI v2 is a demo. Its output is an **indicative estimate only**: hidden damage is not assessed,
and it is **not a claim decision**, survey report or repair quotation.

## Detection
- **Training data:** the damage model is trained on one dataset (CarDD, 4,000 images, mostly close-ups of
  Chinese-market cars on web photos). It has not been tested on Indian-market cars, Indian road and light
  conditions, phone photos taken by claimants, night photos, rain or dirt.
- **Classes:** there are 6 damage classes only. It cannot recognise bumper tears, missing parts, paint
  flaking, corrosion, misaligned panels, underbody, mechanical, electrical or interior damage. Anything else
  is either missed or forced into one of the 6 classes.
- **Accuracy:** accuracy differs a lot by class (see MODEL_CARD.md). Scratches and cracks are thin and
  low-contrast, and are missed or merged more often than glass, lamp or tyre damage.
- **Photos are independent:** the same dent seen in two photos becomes two items, and the user must delete
  the duplicate. There is no multi-view fusion.
- **Views:** v2 infers each photo's view from the parts the model finds; there is no view entry. With fewer
  than 2 confident parts (a close-up) the view is "close-up" and parts fall back to the damage type.
  Nothing checks that the photo shows a car.

## Part assignment
- **Parts model:** it is trained on 998 CC0 images from a different source. When no part overlaps a damage
  by at least 20 %, or the part is implausible (for example a flat tyre on a door), the part comes from the
  view (for example a broken lamp in a front view becomes the headlamp) or is set to "unknown". Front and
  rear doors are separate classes. Left and right come from geometry, not from the model: 87 % correct
  when decided, decided for 88 % of sided parts on upright test photos (MODEL_CARD.md section 2b). A
  wrong or blank side must be fixed by the user.

## Severity
- **Rules:** a hand-set rubric (type, mask area relative to the part or photo, count) decides severity. It
  was not learned or validated against assessor grades. Mask area in a 2-D photo depends on distance and
  angle, so a close-up of a small scratch can read as "severe".

## Pricing
- The 60 models from 13 makes have uneven coverage. Five anchors supply segment estimates widened by 10% for missing prices. The public fallback has 215 rows and the initial private snapshot has 329. A source URL does not verify compatibility, labour, stock or the final invoice.
- Supplier refresh is manual. A database check can reuse cached or local prices. Review the reference printed in each report. Uploaded session rates override matching items.
- **Unpriced items:** an item with no price row is shown and adds INR 0 to the total, with a warning.
- **Total:** the estimate is the plain sum of item ranges. It is not a calibrated interval, and nothing
  handles overlapping labour, such as one paint job for adjacent panels.
- **Year, variant, fuel, city:** recorded in the report but they do not change prices. There is no
  depreciation and no policy terms.

## Privacy and operations
- **Uploads:** photos are decoded in memory with EXIF dropped, and the upload temp file is deleted straight
  away. Generated Word and PDF reports are temp files purged within about 15 minutes.
  **Number plates and faces are not blurred** in the overlays or the reports.
- **Personal data in reports:** the name, mobile, email, address, registration and policy details typed
  into the report form go only into the generated files. They are not logged or stored by the app, but
  whoever downloads the report is responsible for it.
- **Abuse limit:** per-IP limits of 20 analyses and 60 reports an hour, kept in memory and reset on restart.
- **Hosting:** the Space runs on a free CPU instance. It sleeps when idle, and the first request after
  sleep is slow while the models load.
- **Data licence:** see DATA.md. The damage model's training data has restrictive terms that the owner
  chose to accept.
