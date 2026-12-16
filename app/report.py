"""JSON and HTML report builders. All user-editable text is HTML-escaped."""
from __future__ import annotations

import base64
import html
import json
from datetime import UTC, datetime

import cv2
import numpy as np

from . import DISCLAIMER, __version__
from .pricing import fmt_inr

CATALOGUE_NOTICE = (
    "Prices come from data/price_catalogue.csv: public web sources where marked 'sourced', otherwise "
    "assumptions. The catalogue has not been validated against workshop invoices."
)


def build(vehicle: dict, photos: list[dict], items: list[dict], totals: tuple[int, int], model_status: dict) -> dict:
    return {
        "report": "AutoClaim AI indicative damage estimate",
        "app_version": __version__,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "vehicle": vehicle,
        "photos": photos,
        "items": items,
        "estimate_inr": {"min": int(totals[0]), "max": int(totals[1]), "basis": "sum of item ranges",
                         "unpriced_items": [it.get("item") for it in items
                                            if str(it.get("price_basis", "")).startswith("unpriced")]},
        "pricing_notice": CATALOGUE_NOTICE,
        "models": model_status,
        "severity_basis": "rule-based rubric (damage type, relative mask area, count); indicative",
    }


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)


def _img_tag(rgb: np.ndarray, max_side: int = 900) -> str:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return ""
    return f'<img alt="annotated photo" src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}">'


def to_html(report: dict, overlays: list[np.ndarray] | None = None) -> str:
    e = html.escape
    v = report["vehicle"]
    rows = "".join(
        "<tr>" + "".join(f"<td>{e(str(it.get(k, '')))}</td>" for k in
                         ("item", "photo", "view", "part", "damage", "severity", "operation")) +
        f"<td>{e(fmt_inr(it.get('min_inr', 0)))} – {e(fmt_inr(it.get('max_inr', 0)))}</td>"
        f"<td>{e(str(it.get('price_basis', '')))}</td></tr>"
        for it in report["items"]
    ) or '<tr><td colspan="9">No damage items.</td></tr>'
    photos = "".join(
        f"<li>Photo {e(str(p['photo']))} ({e(p['view'])}): {e(p['quality'])}</li>" for p in report["photos"]
    )
    imgs = "".join(f"<figure>{_img_tag(o)}<figcaption>Photo {i}</figcaption></figure>"
                   for i, o in enumerate(overlays or [], start=1) if o is not None)
    est = report["estimate_inr"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>AutoClaim AI indicative estimate</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1b1b1b}}
.disclaimer{{border:2px solid #b45309;background:#fff7ed;padding:.75rem 1rem;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{border:1px solid #ccc;padding:.35rem .5rem;text-align:left}}
th{{background:#f3f4f6}}figure{{display:inline-block;margin:.5rem}}img{{max-width:440px;height:auto}}
.total{{font-size:1.3rem;font-weight:600}}
</style></head><body>
<h1>AutoClaim AI: indicative damage estimate</h1>
<p class="disclaimer"><strong>{e(report['disclaimer'])}</strong></p>
<p>Vehicle: {e(str(v.get('model', '')))} ({e(str(v.get('year', '')))}) · Generated {e(report['generated_at'])} · v{e(report['app_version'])}</p>
<p class="total">Indicative estimate: {e(fmt_inr(est['min']))} – {e(fmt_inr(est['max']))} (incl. GST)</p>
{('<p><strong>Not priced (adds ₹0):</strong> item(s) ' + e(', '.join(map(str, est['unpriced_items']))) + '</p>') if est.get('unpriced_items') else ''}
<h2>Damage items</h2>
<table><thead><tr><th>#</th><th>Photo</th><th>View</th><th>Part</th><th>Damage</th><th>Severity (indicative)</th>
<th>Operation</th><th>Range (INR)</th><th>Price basis</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Photos</h2><ul>{photos}</ul>{imgs}
<h2>Notes</h2><ul><li>{e(report['pricing_notice'])}</li><li>Severity: {e(report['severity_basis'])}.</li>
<li>Uploaded photos are processed in memory and not stored.</li></ul>
</body></html>"""
