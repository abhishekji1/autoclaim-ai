# AutoClaim AI v1

AutoClaim AI is a web demo. Upload 1 to 6 car photos, and it returns the detected damage, the affected
part, an indicative severity and an indicative repair cost range in INR, with an editable report you can
download as JSON or HTML.

> **Indicative estimate only. Hidden damage is not assessed. This is not a claim decision.**

- **Live demo:** https://huggingface.co/spaces/abhishek-1-gglacc/autoclaim-ai (CPU; it sleeps when idle, so the first request is slow)
- **Model metrics:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Limitations:** [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- **Data and licences:** [docs/DATA.md](docs/DATA.md)
- **Deferred work:** [V2_BACKLOG.md](V2_BACKLOG.md)

## How it works
1. **Quality gate** (`app/quality.py`): OpenCV checks blur (Laplacian variance), exposure and resolution, and rejects bad photos with a reason.
2. **Damage** (`app/damage.py`): YOLO11s-seg trained on CarDD finds dent, scratch, crack, glass shatter, broken lamp and flat tyre.
3. **Parts** (`app/parts.py`): YOLO11n-seg trained on a CC0 set of 21 car-part classes. Each damage goes to the part with the largest mask overlap, or a view-based default, and the user can always change it.
4. **Severity** (`app/severity.py`): a rule-based rubric over damage type, relative mask area and count gives minor, moderate or severe. It is indicative.
5. **Pricing** (`app/pricing.py`): `data/price_catalogue.csv` covers the Swift, Baleno, i20, Nexon and XUV700. Each row has a parts and labour range, GST, and a source URL or the mark "assumption". The estimate is the sum of item ranges.
6. **Report** (`app/report.py`): JSON and HTML. The UI (`gradio_app.py`) is a thin layer over `app/pipeline.py`, so v2 can add FastAPI on the same core.

Privacy: photos are decoded in memory with EXIF dropped, and the upload temp files are deleted right away. Nothing is stored.

## Run locally
```bash
py -3.12 -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt   # Windows
# weights: put damage_best.pt and parts_best.pt in ./weights, or set HF_TOKEN with read access to the model repo
.venv/Scripts/python gradio_app.py            # http://127.0.0.1:7860
.venv/Scripts/python -m pytest -q             # the model smoke tests skip without weights
.venv/Scripts/python scripts/e2e_check.py http://127.0.0.1:7860/
```

## Training
`training/autoclaim_train.ipynb` is the Kaggle notebook (built from `training/train_autoclaim.py` by
`training/build_notebook.py`). It runs as one Kaggle GPU job: damage model, then parts model, each followed by a held-out test evaluation.
```bash
python training/build_notebook.py && kaggle kernels push -p training/_kernel --accelerator NvidiaTeslaT4
kaggle kernels output kabhishekk1/autoclaim-ai-train -p training/output
```

## Deploy
On every push to `main`, GitHub Actions runs lint, then unit tests, then a model smoke test on 2 sample images, then deploys to the Space (`scripts/deploy_space.py`).
Weights live in the private HF model repo `abhishek-1-gglacc/autoclaim-ai-models`. The Space reads them with its `HF_TOKEN` secret.

## Licence
AGPL-3.0 (see `LICENSE`), because the app uses Ultralytics YOLO (AGPL-3.0). The training data licences are in docs/DATA.md.
