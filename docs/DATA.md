# Data and licences

No dataset files and no model weights are stored in this Git repository. Weights live in the private
Hugging Face model repo `abhishek-1-gglacc/autoclaim-ai-models`. Training data is attached to a private
Kaggle notebook as Kaggle datasets.

## 1. Damage model: CarDD

| | |
|---|---|
| Dataset | CarDD: A New Dataset for Vision-Based Car Damage Detection (PIC Lab, CAS / USTC) |
| Official page | https://cardd-ustc.github.io/ (licensing form: https://cardd-ustc.github.io/docs/CarDD_license.pdf) |
| Copy used | Kaggle `issamjebnouni/cardd` (an **unofficial re-upload**, licence field "unknown") |
| Content used | 4,000 images; COCO polygons for 6 classes: dent, scratch, crack, glass shatter, lamp broken, tire flat |
| Split | Official CarDD train / val / test = 2,816 / 810 / 374 images (8,740 instances after conversion). `test` is held out and used once for reporting. |
| Split by vehicle | **Not possible**: CarDD metadata (`image_info.xlsx`) has shooting angle, completeness and colour, but no vehicle ID. The official split is used as is. |

**Official terms (summarised from the licensing form, read 2026-12-17):** the dataset is the property of
PIC Lab and is protected by copyright. Research use is encouraged, but the user must first get prior
consent from PIC Lab. Commercial use needs PIC Lab's authorisation. The dataset must not be distributed
or broadcast to third parties, in whole or in part, without authorisation. Publications must cite the paper.

**Owner decision (2026-12-17):** the project owner was told that the Kaggle copy is an unofficial
re-upload and that the official terms need prior consent. The owner chose to train on it and accept the
risk. What follows from that:
- no CarDD images or annotations are in this repo, in the Space or in any artefact we publish;
- the public Space serves **weights trained on CarDD**, which may need PIC Lab's consent. If PIC Lab objects,
  take the Space down or retrain on a licensed dataset (see V2_BACKLOG.md);
- the demo is non-commercial.

Citation:
```
@ARTICLE{CarDD, author={Wang, Xinkuang and Li, Wenjing and Wu, Zhongcheng},
 journal={IEEE Transactions on Intelligent Transportation Systems},
 title={CarDD: A New Dataset for Vision-Based Car Damage Detection},
 year={2023}, volume={24}, number={7}, pages={7202-7214}, doi={10.1109/TITS.2023.3258480}}
```

## 2. Parts model: Humans in the Loop "Car Parts and Car Damages" (CC0 1.0)

| | |
|---|---|
| Source | Kaggle `humansintheloop/car-parts-and-car-damages` |
| Licence | **CC0 1.0** (public domain dedication by Humans in the Loop) |
| Content used | 998 images with polygons for 21 car-part classes (in the upload, this sits in the folder confusingly named "Car damages dataset"; we pick the folder by its `meta.json`) |
| Split | Seeded random 80 / 10 / 10 (798 / 100 / 100). No vehicle ID either, so near-duplicate photos of one car may fall into different splits; parts metrics may be optimistic. |

The two CI smoke-test photos in `tests/fixtures/` (`hitl_cc0_101.jpg`, `hitl_cc0_105.jpg`) come from this CC0
dataset (its damage subset). We picked photos with no readable number plate.

## 3. Datasets reviewed but not used

| Dataset | Why not |
|---|---|
| VehiDE (Kaggle `hendrichscullen/...`) | CC BY-NC 4.0, research-only, no redistribution; no flat-tyre class |
| CarDD copies on Roboflow Universe tagged CC BY 4.0 | probably CarDD re-uploads, so the tag may not be valid; would also need a Roboflow API key |
| TQVCD (Kaggle `tcoa08kabhishek/tqvcd-v1`) | 120 classification images (front/rear x normal/breakage/crushed), no masks; CC BY-NC-SA 4.0 |
| Stanford Cars | make/model recognition (v2 backlog) |
| COCO car damage (`lplenka/...`, CC0) | 1 generic "damage" class, about 80 images |

## 4. Price catalogue

The public fallback has 215 rows across five anchor models. At V2 launch the private database and owner's local CSV contain 329 rows. Of these, 55 carry a source URL and 274 are marked as assumptions. Labour and paint can be estimates. Workshop invoice validation remains outstanding. The separate AutoParts India publisher checks the V2 catalogue and retains supplier observations locally.

- `data/vehicles.csv` lists 60 models from 13 makes. Model-specific rows take priority.
- `data/segments.csv`: each segment names 1 or 2 anchor catalogue models. A model without its own rows gets
  the union of the anchors' ranges, widened by 10 % each way, and every item is marked "segment estimate".
- `data/price_list_template.csv`: a dealer, workshop or insurer can upload a CSV
  (`part, operation, min_inr, max_inr, notes`; up to 500 rows, file up to 200 KB). It overrides the catalogue
  for that session only, is read into memory, and the upload is deleted. Items priced from it are marked
  "your price list".

## 5. Software licence: Ultralytics AGPL-3.0

The models are trained and served with Ultralytics YOLO (YOLO11), licensed **AGPL-3.0**. That is why this
repository, including the Space's code, is published under AGPL-3.0 (see `LICENSE`), and why the trained weights
count as derived works under the same terms. Commercial closed-source use would need an Ultralytics
Enterprise licence.

## 6. Spare-part price sources checked for v2 (2026-12-21)

The owner asked for web scraping or an API to fill price gaps across brands and models. Before collecting
anything we read each site's terms and robots.txt. None of them can be scraped today:

| Source | What it has | Automated access | Evidence |
|---|---|---|---|
| Maruti Suzuki Genuine Parts (marutisuzuki.com/genuine-parts) | MRP of genuine parts by part number | **Not allowed** | [Terms of use](https://www.marutisuzuki.com/terms-of-use): no extraction or re-use of content without MSIL's written consent |
| GoMechanic (gomechanic.in) | service and denting/painting prices | **Not allowed** | [Terms](https://gomechanic.in/terms) prohibit spiders, robots and similar tools |
| Ride N Repair (ridenrepair.com) | repair cost guides | **Not allowed** | [Terms](https://www.ridenrepair.com/terms-and-conditions): no automated means unless approved in writing |
| boodmo (boodmo.com) | large OEM and aftermarket catalogue with prices | **Not verified** | robots.txt allows generic crawlers, but the [terms page](https://boodmo.com/pages/terms-of-use/) renders only in a browser and has no public API. A third-party [Apify boodmo scraper](https://apify.com/kjernekode/boodmo-com-scraper/api/openapi) exists, but using it does not give boodmo's permission, so we did not |
| Spinny, Hyundai, Toyota, Mahindra | some part or service prices | **Not verified** | terms page empty or 404 when checked |
| CarDekho / CarWale spare-part pages | used to list part prices per model | **Gone** | the [CarWale](https://www.carwale.com/maruti-suzuki-cars/swift/spare-parts-price/) and [CarDekho](https://www.cardekho.com/maruti/swift/spare-parts-price) pages no longer exist |
| jectec.in | aftermarket parts | **Gone** | [spare-parts page](https://jectec.in/spare-parts/) redirects to a 404 |

No free, public Indian spare-parts price API was found.

**What v2 ships instead:** `scripts/price_collector.py`, a polite collector that fetches only from sources
marked `"automated_access": true` in `data/price_sources.json` (set by a person who has read the terms or
holds written permission, with the evidence recorded) **and** allowed by robots.txt, at least 5 s apart (or
the site's Crawl-delay, robots.txt requests included, with robots.txt read once per site), refusing every
redirect (the new URL was never permission-checked), reading only schema.org Product/Offer JSON-LD. Permission
covers the listed host and its www twin only, not other subdomains. Every source is currently `false` or
`null`, so it collects nothing until permission is obtained. Collected rows are reviewed by a person and then
merged into the catalogue with their URL as the source (MRP including GST is converted to ex-GST).

```bash
python scripts/price_collector.py check https://boodmo.com/catalog/        # registry + robots decision only
python scripts/price_collector.py collect --source boodmo @urls.txt        # refuses unless permitted
python scripts/price_collector.py merge data/collected/boodmo_2026-12-21.csv
```

The fastest route to real prices is a dealer's or insurer's own rate list, uploaded as a CSV in the app,
or a data agreement with a parts marketplace such as boodmo.
