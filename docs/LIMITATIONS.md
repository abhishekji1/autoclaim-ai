# Limitations (v1)

AutoClaim AI v1 is a demo. Its output is an **indicative estimate only**: hidden damage is not assessed,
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
- **Views:** the user picks each photo's view. Nothing checks that it is right or that the photo shows a car.

## Part assignment
- **Parts model:** it is trained on 998 CC0 images from a different source. When no part overlaps a damage
  by at least 20 %, or the part is implausible (for example a flat tyre on a door), the part comes from the
  view (for example a broken lamp in a front view becomes the headlamp) or is set to "unknown". Front and
  rear doors and left and right sides are not separated by the model.

## Severity
- **Rules:** a hand-set rubric (type, mask area relative to the part or photo, count) decides severity. It
  was not learned or validated against assessor grades. Mask area in a 2-D photo depends on distance and
  angle, so a close-up of a small scratch can read as "severe".

## Pricing
- **Catalogue:** 215 rows for 5 models. 29 rows have a public web source for the part or panel price, 186 are assumptions, and all labour
  figures are assumptions. Nothing has been validated against invoices or insurer data. Variant, trim,
  metallic paint, city, dealer and parts availability are ignored.
- **Unpriced items:** an item with no catalogue row is shown and adds ₹0 to the total, with a warning.
- **Total:** the estimate is the plain sum of item ranges. It is not a calibrated interval, and nothing
  handles overlapping labour, such as one paint job for adjacent panels.
- **Year:** the vehicle year is recorded but does not change prices. There is no depreciation and no
  policy terms.

## Privacy and operations
- **Uploads:** photos are decoded in memory with EXIF dropped, and the upload temp file is deleted straight
  away. Generated reports are temp files purged within about 15 minutes. **Number plates and faces are not
  blurred** in the overlays or the HTML report.
- **Abuse limit:** a per-IP limit of 20 analyses an hour, kept in memory and reset on restart.
- **Hosting:** the Space runs on a free CPU instance. It sleeps when idle, and the first request after
  sleep is slow while the models load.
- **Data licence:** see DATA.md. The damage model's training data has restrictive terms that the owner
  chose to accept.
