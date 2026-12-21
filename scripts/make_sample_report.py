"""Build the dummy sample report (Word + PDF) from the two CC0 fixture photos with made-up customer details.

Usage: python scripts/make_sample_report.py [out_dir]   (default docs/samples). Needs the model weights.
All personal details below are fictitious.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import pricing, report  # noqa: E402
from app.pipeline import analyze, price_items  # noqa: E402

DUMMY = {
    "prepared_for": "Insurer / surveyor",
    "name": "Ravi Kumar (sample)", "phone": "98765 43210", "email": "ravi.kumar@example.com",
    "address": "Baner, Pune, Maharashtra",
    "registration": "MH 12 AB 1234", "variant": "VXi (sample)", "fuel": "Petrol", "odometer_km": "42,300",
    "insurer": "Sample General Insurance Ltd.", "policy_no": "POL-0000-1234", "claim_no": "CLM-2026-000123",
    "incident_date": "2026-12-15", "incident_place": "Pune",
    "description": "Front-end collision at low speed; bumper and headlamp area damaged (sample text).",
    "preparer_name": "A. Surveyor (sample)", "preparer_org": "Sample Motors Service Centre",
    "preparer_phone": "+91 91234 56789",
}


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    photos = [np.array(Image.open(ROOT / "tests" / "fixtures" / f).convert("RGB"))
              for f in ("hitl_cc0_101.jpg", "hitl_cc0_105.jpg")]
    model = "Swift"
    res = analyze(photos, model)
    totals = price_items(res.items, model)
    details, problems = report.validate_details(DUMMY)
    assert not problems, problems
    veh = pricing.vehicles()[model]
    photo_rows = [{"photo": p.index, "view": p.view, "quality": p.quality.message(), "damages": p.n_damages}
                  for p in res.photos]
    now = dt.datetime(2026, 12, 21, 15, 30, tzinfo=report.IST)
    rep = report.build(details, {"make": veh.make, "model": veh.model, "year": 2022, "catalogue": pricing.catalogue_snapshot()[1]}, photo_rows, res.items,
                       totals, res.model_status, report_id="AC-20261221-SAMPLE", now=now)
    overlays = [p.overlay for p in res.photos]
    (out / "AutoClaim_sample_report.docx").write_bytes(report.to_docx(rep, overlays))
    (out / "AutoClaim_sample_report.pdf").write_bytes(report.to_pdf(rep, overlays))
    print("items:", [(i["part"], i["side"], i["damage"], i["severity"], i["min_inr"], i["max_inr"]) for i in res.items])
    print("views:", [(p.index, p.view, p.view_reason) for p in res.photos])
    print("written to", out)


if __name__ == "__main__":
    main()
