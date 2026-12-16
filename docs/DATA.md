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

`data/price_catalogue.csv`: 215 rows (5 models x 43 part/operation combinations). **29 rows** cite a
public web page that was fetched and showed a relevant price (`source_status = sourced`); **186 rows** are
marked `assumption` (17 rows were downgraded after an independent spot-check found the page did not support the number). Labour figures are assumptions even on sourced rows. GST is 18 % on every row (auto
parts HSN 8708 and tyres moved to 18 % from 22 Sep 2025, as cited in row 1). The catalogue has **not been
validated** against workshop invoices or insurer data.

## 5. Software licence: Ultralytics AGPL-3.0

The models are trained and served with Ultralytics YOLO (YOLO11), licensed **AGPL-3.0**. That is why this
repository, including the Space's code, is published under AGPL-3.0 (see `LICENSE`), and why the trained weights
count as derived works under the same terms. Commercial closed-source use would need an Ultralytics
Enterprise licence.
