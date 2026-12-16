"""AutoClaim AI v1: Gradio UI over the app/ core.

Privacy: each uploaded photo is decoded in memory with EXIF dropped, then its temp file is deleted and the
upload widget is cleared. Reports are temp files purged by Gradio's cache cleaner (delete_cache).
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from app import DISCLAIMER, VIEWS, __version__, damage, parts, pricing, report, severity
from app.guard import RateLimiter, RateLimitExceeded, client_ip
from app.pipeline import ITEM_COLUMNS, MAX_PHOTOS, analyze, price_items, validate_item

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("autoclaim")

ANALYZE_LIMIT = RateLimiter(int(os.getenv("AUTOCLAIM_ANALYSES_PER_HOUR", "20")))
EDITABLE = ["part", "damage", "severity", "operation"]
THIS_YEAR = dt.date.today().year
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.simplefilter("error", Image.DecompressionBombWarning)
MAX_ITEMS = 60


def load_and_forget(path: str) -> np.ndarray:
    """Decode an upload to RGB in memory (EXIF orientation applied, all metadata dropped), then delete it."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.array(im.convert("RGB"))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return rgb


def items_df(items: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{c: it.get(c, "") for c in ITEM_COLUMNS} for it in items], columns=ITEM_COLUMNS)


def df_items(df) -> list[dict]:
    if df is None:
        return []
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df, columns=ITEM_COLUMNS)
    out = []
    for rec in df.to_dict("records")[:MAX_ITEMS]:
        if str(rec.get("item", "")).strip() in ("", "nan", "None"):
            continue
        rec = {k: (v.strip() if isinstance(v, str) else v) for k, v in rec.items()}
        out.append(rec)
    return out


def total_md(items: list[dict], vehicle_model: str, problems: list[str] | None = None) -> str:
    lo, hi = price_items(items, vehicle_model)
    unpriced = [str(it["item"]) for it in items if str(it.get("price_basis", "")).startswith("unpriced")]
    n_assume = sum(1 for it in items if str(it.get("price_basis", "")).startswith("assumption"))
    lines = [f"### Indicative estimate: {pricing.fmt_inr(lo)} – {pricing.fmt_inr(hi)} (incl. GST)",
             f"{len(items)} item(s) · sum of item ranges · {n_assume} item(s) priced from catalogue *assumptions*"]
    if unpriced:
        lines.append(f"⚠️ No catalogue price for item(s) {', '.join(unpriced)}; they add ₹0. Change part or operation.")
    for p in problems or []:
        lines.append(f"⚠️ {p}")
    return "\n\n".join(lines)


def _forget_all(paths) -> None:
    for p in paths:
        if p:
            try:
                os.remove(p)
            except OSError:
                pass


def run_analysis(vehicle_model, year, *args, request: gr.Request = None):
    imgs = args[:MAX_PHOTOS]
    try:
        return _run_analysis(vehicle_model, year, *args, request=request)
    finally:
        _forget_all(imgs)  # uploads never outlive the request, on success or on any error path


def _run_analysis(vehicle_model, year, *args, request: gr.Request = None):
    imgs, views = args[:MAX_PHOTOS], args[MAX_PHOTOS:]
    if vehicle_model not in pricing.MODELS:
        raise gr.Error("Pick the vehicle model.")
    try:
        year = int(year)
    except (TypeError, ValueError, OverflowError):
        raise gr.Error("Enter the vehicle year.")
    if not 1990 <= year <= THIS_YEAR + 1:
        raise gr.Error(f"Year must be between 1990 and {THIS_YEAR + 1}.")
    if not any(imgs):
        raise gr.Error("Upload at least one photo (up to 6).")
    for i, (path, view) in enumerate(zip(imgs, views), start=1):
        if path and view not in VIEWS:
            raise gr.Error(f"Pick the view for photo {i} (front, rear, left, right or close-up), then upload again.")
    key = client_ip(dict(request.headers) if request else None, request.client.host if request and request.client else None)
    try:  # only well-formed requests use up the quota
        ANALYZE_LIMIT.check(key, "analyses")
    except RateLimitExceeded as exc:
        raise gr.Error(str(exc))
    pairs = []
    for i, (path, view) in enumerate(zip(imgs, views), start=1):
        if not path:
            continue
        try:
            pairs.append((load_and_forget(path), view))
        except Exception:
            raise gr.Error(f"Photo {i} could not be read as an image (or it is too large).")

    res = analyze(pairs, vehicle_model)
    if not res.model_status.get("damage_model"):
        raise gr.Error("The damage model is not available right now. Please try again later.")

    photo_lines, gallery, overlays = [], [], []
    for p in res.photos:
        status = "✅ accepted" if p.quality.ok else "❌ " + p.quality.message()
        extra = f" · {p.n_damages} damage(s) found" if p.quality.ok else ""
        photo_lines.append(f"- **Photo {p.index}** ({p.view}): {status}{extra}  "
                           f"<small>sharpness {p.quality.blur_var:.0f}, brightness {p.quality.brightness:.0f}</small>")
        if p.overlay is not None:
            gallery.append((p.overlay, f"Photo {p.index} ({p.view})"))
            overlays.append(p.overlay)
    if not any(p.quality.ok for p in res.photos):
        photo_lines.append("\nNo photo passed the quality gate. Retake the photos and upload again.")
    elif not res.items:
        photo_lines.append("\nNo damage detected in accepted photos. You can add items manually below.")
    if not res.model_status.get("parts_model"):
        photo_lines.append("\nParts model unavailable: parts were set from the view; check each one.")

    state = {
        "vehicle": {"model": vehicle_model, "year": year},
        "photos": [{"photo": p.index, "view": p.view, "quality": p.quality.message(),
                    "sharpness": round(p.quality.blur_var, 1), "brightness": round(p.quality.brightness, 1),
                    "damages": p.n_damages} for p in res.photos],
        "overlays": [_small(o) for o in overlays],
        "model_status": res.model_status,
    }
    cleared = [None] * MAX_PHOTOS
    return ("\n".join(photo_lines), gallery, items_df(res.items), total_md(res.items, vehicle_model),
            state, gr.update(choices=_item_choices(res.items), value=None), *cleared)


def _small(rgb: np.ndarray, side: int = 900) -> np.ndarray:
    s = min(1.0, side / max(rgb.shape[:2]))
    return rgb if s >= 1 else cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _item_choices(items):
    return [str(it["item"]) for it in items]


def _item_no(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError, OverflowError):
        return None


def _problems(items: list[dict]) -> list[str]:
    problems = [e for it in items for e in validate_item(it)]
    nos = [str(it.get("item")) for it in items]
    dups = sorted({n for n in nos if nos.count(n) > 1})
    if dups:
        problems.append(f"duplicate item number(s): {', '.join(dups)}")
    return problems


def recompute(df, vehicle_model):
    items = df_items(df)
    problems = _problems(items)
    lo_hi = total_md(items, vehicle_model, problems)
    return items_df(items), lo_hi


def pick_item(item_no, df):
    for it in df_items(df):
        if str(it["item"]) == str(item_no):
            return it["part"], it["damage"], it["severity"], it["operation"]
    return gr.update(), gr.update(), gr.update(), gr.update()


def apply_edit(item_no, part, dmg, sev, op, df, vehicle_model):
    items = df_items(df)
    if not item_no:
        raise gr.Error("Pick an item number first.")
    for it in items:
        if str(it["item"]) == str(item_no):
            it.update(part=part, damage=dmg, severity=sev, operation=op)
    return (*recompute(items_df(items), vehicle_model), gr.update(choices=_item_choices(items), value=item_no))


def add_item(part, dmg, sev, op, df, vehicle_model):
    items = df_items(df)
    if len(items) >= 60:
        raise gr.Error("Too many items.")
    nxt = max([n for n in (_item_no(it["item"]) for it in items) if n is not None] + [0]) + 1
    sev = sev or "moderate"
    items.append({"item": nxt, "photo": "manual", "view": "", "part": part or parts.UNKNOWN,
                  "damage": dmg or "dent", "severity": sev,
                  "operation": op or severity.default_operation(dmg or "dent", sev, part or ""), "confidence": ""})
    return (*recompute(items_df(items), vehicle_model), gr.update(choices=_item_choices(items), value=str(nxt)))


def delete_item(item_no, df, vehicle_model):
    items = [it for it in df_items(df) if str(it["item"]) != str(item_no)]
    return (*recompute(items_df(items), vehicle_model), gr.update(choices=_item_choices(items), value=None))


def make_reports(df, vehicle_model, state):
    if not state:
        raise gr.Error("Run an analysis first.")
    if vehicle_model not in pricing.MODELS:
        raise gr.Error("Pick the vehicle model.")
    items = df_items(df)
    problems = _problems(items)
    if problems:
        raise gr.Error("Fix the items table first: " + problems[0])
    totals = price_items(items, vehicle_model)
    vehicle = dict(state["vehicle"], model=vehicle_model)
    rep = report.build(vehicle, state["photos"], items, totals, state["model_status"])
    tmp = Path(tempfile.mkdtemp(prefix="autoclaim_"))
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    j = tmp / f"autoclaim_report_{stamp}.json"
    h = tmp / f"autoclaim_report_{stamp}.html"
    j.write_text(report.to_json(rep), encoding="utf-8")
    h.write_text(report.to_html(rep, state.get("overlays")), encoding="utf-8")
    return str(j), str(h)


CSS = ".disclaimer{border:2px solid #b45309;background:#fff7ed;color:#7c2d12;padding:10px 14px;border-radius:8px}"


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AutoClaim AI: indicative car damage estimate", delete_cache=(120, 300)) as demo:
        gr.Markdown(f"# AutoClaim AI <small>v{__version__}</small>\nUpload up to 6 photos of a damaged car. "
                    "You get detected damage, the affected part, an indicative severity and an indicative "
                    "repair cost range in INR, which you can edit.")
        gr.HTML(f'<div class="disclaimer"><strong>{DISCLAIMER}</strong></div>')
        state = gr.State(None)
        with gr.Row():
            vmodel = gr.Dropdown(pricing.MODELS, label="Vehicle model", value=None)
            vyear = gr.Number(label="Year", value=None, precision=0, minimum=1990, maximum=THIS_YEAR + 1)
        img_inputs, view_inputs = [], []
        for row in range(2):
            with gr.Row():
                for col in range(3):
                    i = row * 3 + col + 1
                    with gr.Column(min_width=200):
                        img_inputs.append(gr.Image(type="filepath", sources=["upload"], label=f"Photo {i}", height=200))
                        view_inputs.append(gr.Dropdown(VIEWS, label=f"View of photo {i}", value=None))
        run = gr.Button("Analyse photos", variant="primary")
        photo_status = gr.Markdown()
        gallery = gr.Gallery(label="Detected damage", columns=3, height="auto")
        gr.Markdown("### Damage items\nEdit **part**, **damage**, **severity** or **operation** in the table "
                    "(or use the editor below), then press *Recompute*. Severity is *indicative*.")
        table = gr.Dataframe(headers=ITEM_COLUMNS, value=items_df([]), interactive=True, wrap=True,
                             static_columns=[0, 1, 2, 7, 8, 9, 10], label="Items")
        with gr.Accordion("Edit, add or delete an item", open=False):
            with gr.Row():
                item_no = gr.Dropdown([], label="Item #", value=None)
                e_part = gr.Dropdown(parts.PART_CHOICES, label="Part", value=None)
                e_dmg = gr.Dropdown(damage.DAMAGE_CLASSES, label="Damage", value=None)
                e_sev = gr.Dropdown(severity.SEVERITIES, label="Severity", value=None)
                e_op = gr.Dropdown(pricing.OPERATIONS, label="Operation", value=None)
            with gr.Row():
                b_apply = gr.Button("Apply to item")
                b_add = gr.Button("Add as new item")
                b_del = gr.Button("Delete item", variant="stop")
        b_recompute = gr.Button("Recompute total")
        total = gr.Markdown()
        with gr.Row():
            b_report = gr.Button("Build JSON + HTML report")
            f_json = gr.File(label="JSON report")
            f_html = gr.File(label="HTML report")
        gr.Markdown("Photos are processed in memory with EXIF metadata dropped. They are not stored, and the "
                    "upload slots are cleared after analysis. Prices come from a public-source catalogue in which "
                    "unsourced rows are marked *assumption*; it is **not validated**. Model metrics and limitations "
                    "are in the GitHub repo (docs/).")

        run.click(run_analysis, [vmodel, vyear, *img_inputs, *view_inputs],
                  [photo_status, gallery, table, total, state, item_no, *img_inputs],
                  concurrency_limit=2)
        b_recompute.click(recompute, [table, vmodel], [table, total])
        table.input(recompute, [table, vmodel], [table, total])
        vmodel.change(recompute, [table, vmodel], [table, total])
        item_no.change(pick_item, [item_no, table], [e_part, e_dmg, e_sev, e_op])
        b_apply.click(apply_edit, [item_no, e_part, e_dmg, e_sev, e_op, table, vmodel], [table, total, item_no])
        b_add.click(add_item, [e_part, e_dmg, e_sev, e_op, table, vmodel], [table, total, item_no])
        b_del.click(delete_item, [item_no, table, vmodel], [table, total, item_no])
        b_report.click(make_reports, [table, vmodel, state], [f_json, f_html])
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2, max_size=32).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        max_file_size="15mb", css=CSS, show_error=True,
    )
