# AutoClaim AI v2.1

[Open the demo](https://huggingface.co/spaces/abhishek-1-gglacc/autoclaim-ai) | [CI](https://github.com/abhishekji1/autoclaim-ai/actions/workflows/ci.yml) | [Live check](https://github.com/abhishekji1/autoclaim-ai/actions/workflows/live-check.yml) | [AGPL-3.0](LICENSE)

![Reviewing a sample assessment on the deployed app](docs/media/demo.gif)

[Watch the full demo recorded on the public Space on 21 December 2026](docs/media/demo.mp4)

AutoClaim AI is a web demo. Upload 1 to 6 car photos (nothing else to tag), and it returns the detected
damage, the affected part with its left/right side, an indicative severity and an indicative repair cost
range in INR. You can edit the items, fill in the customer, vehicle and claim details, and download a
**Word and PDF estimate report** for a vehicle owner, a dealer or workshop, or an insurer or surveyor.

What changed from v1: [CHANGELOG.md](CHANGELOG.md). A sample report: [docs/samples/](docs/samples/).

> **Indicative estimate only. Hidden damage is not assessed. This is not a claim decision.**

- **Live demo:** https://huggingface.co/spaces/abhishek-1-gglacc/autoclaim-ai (CPU; it sleeps when idle, so the first request is slow)
- **Model metrics:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Limitations:** [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- **Data and licences:** [docs/DATA.md](docs/DATA.md)
- **Deferred work:** [V2_BACKLOG.md](V2_BACKLOG.md)
- **Spare-part price sources:** [docs/DATA.md section 6](docs/DATA.md)

## Example and guides

A two-photo test using the 2023 Hyundai Creta price selection returned four findings and an initial range of INR 15,384 to 68,226. Both photos produced a bumper scratch. Review overlapping findings before using the total.

[User manual and tests](Documentations/03_AutoClaim_AI_User_Manual_and_Sample_Tests.pdf) | [Blueprint](Documentations/01_AutoClaim_AI_Project_Blueprint.pdf) | [Limits](Documentations/02_AutoClaim_AI_Resources_and_Quotas.pdf) | [Measurements](Documentations/04_AutoClaim_AI_Performance_Metrics.pdf)

## How it works
1. **Quality gate** (`app/quality.py`): OpenCV checks blur (Laplacian variance), exposure and resolution, and rejects bad photos with a reason.
2. **Damage** (`app/damage.py`): YOLO11s-seg trained on CarDD finds dent, scratch, crack, glass shatter, broken lamp and flat tyre.
3. **Parts** (`app/parts.py`): YOLO11n-seg trained on a CC0 set of 21 car-part classes. Each damage goes to the part with the largest mask overlap, or a view-based default, and the user can always change it.
   The **view** of each photo and the **left/right side** of each part are worked out from where the parts sit (`app/view.py`); the user no longer types a view.
4. **Severity** (`app/severity.py`): a rule-based rubric over damage type, relative mask area and count gives minor, moderate or severe. It is indicative.
5. **Pricing** uses a session list first, then model-specific prices, then labelled segment estimates where available. The 60 models span 13 makes. The initial private snapshot and owner's local CSV have 329 rows. The public fallback contains 215 rows across five anchors.
6. **Report** (`app/report.py`): Word (python-docx) and PDF (reportlab) only, with customer, vehicle, claim, estimate, items, annotated photos, notes and a sign-off block. The UI (`gradio_app.py`) is a thin layer over `app/pipeline.py`.

## Price updates and privacy

The backend checks the private Hugging Face dataset on demand at most once every 15 minutes per process. It verifies the revision, checksum, database structure, coverage and ranges. An outage leaves the last good snapshot active in memory. A cold start falls back to the bundled CSV. The total and reports identify the price source. Supplier collection and publishing are manual in the separate AutoParts India project.

Set AUTOCLAIM_PRICE_TOKEN to a dataset read token or use an authorised Hugging Face login. AUTOCLAIM_LOCAL_ONLY=1 uses local prices. Keep credentials outside the repository.

Photos, claim details and reports may remain until session or cache cleanup. They are excluded from the price database. Use sample details on the demo. Remove repeated damage across photos before exporting.

## Run locally
```bash
py -3.12 -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt   # Windows
# weights: put damage_best.pt and parts_best.pt in ./weights, or set HF_TOKEN with read access to the model repo
.venv/Scripts/python gradio_app.py            # http://127.0.0.1:7860
.venv/Scripts/python -m pytest -q             # the model smoke tests skip without weights
.venv/Scripts/python scripts/make_sample_report.py   # rebuild docs/samples/ (needs weights)
.venv/Scripts/python scripts/eval_side.py --help     # left/right accuracy on Carparts-Seg
.venv/Scripts/python scripts/e2e_check.py http://127.0.0.1:7860/
```

## Training

V2 uses the V1 weights. GitHub retains the training scripts under training/. In the local workspace they are in the sibling V1 folder.

## Deploy
On code pushes to `main`, GitHub Actions runs lint, then unit tests, then a model smoke test on 2 sample images, then deploys to the Space (`scripts/deploy_space.py`).
After successful main deployments, Live check exercises the public app using CC0 samples and fictional details. It can also be run manually.

Weights live in the private HF model repo `abhishek-1-gglacc/autoclaim-ai-models`. The Space reads them with its `HF_TOKEN` secret.

## Licence
AGPL-3.0 (see `LICENSE`), because the app uses Ultralytics YOLO (AGPL-3.0). The training data licences are in docs/DATA.md.
