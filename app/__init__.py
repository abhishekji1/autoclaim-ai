"""AutoClaim AI v1 core: quality gate, damage + parts segmentation, severity, pricing, report.

The UI (gradio_app.py) is a thin layer over these modules so a later FastAPI front-end can reuse them.
"""

import os

# Never let Ultralytics pip-install packages or phone home at inference time.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "1")

__version__ = "1.0.0"

DISCLAIMER = (
    "Indicative estimate only. Hidden damage is not assessed. "
    "This is not a claim decision, a survey report or a repair quotation."
)

VIEWS = ["front", "rear", "left", "right", "close-up"]
