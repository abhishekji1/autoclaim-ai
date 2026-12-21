"""AutoClaim AI v2: Gradio UI over the app/ core.

v2 changes: photos only (the view of each photo is inferred from the detected parts), models and makes from vehicles.csv,
an optional session-only price list upload, customer / vehicle / claim details, and Word + PDF reports only.

Privacy: each uploaded photo is decoded in memory with EXIF dropped, then its temp file is deleted and the
upload widget is cleared. Uploaded price lists are read into memory and deleted. Reports are temp files:
Gradio's cache cleaner (delete_cache) removes its copies and purge_old_reports() removes the originals after
15 minutes. Temporary files may persist until the next cleanup cycle.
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

from app import DISCLAIMER, __version__, damage, parts, pricing, report, severity
from app.guard import RateLimiter, RateLimitExceeded, client_ip
from app.pipeline import ITEM_COLUMNS, MAX_PHOTOS, analyze, price_items, validate_item
from app.view import SIDED_PARTS, SIDES

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("autoclaim")

ANALYZE_LIMIT = RateLimiter(int(os.getenv("AUTOCLAIM_ANALYSES_PER_HOUR", "20")))
REPORT_LIMIT = RateLimiter(int(os.getenv("AUTOCLAIM_REPORTS_PER_HOUR", "60")))
THIS_YEAR = dt.date.today().year
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.simplefilter("error", Image.DecompressionBombWarning)
MAX_ITEMS = 60
MAX_PRICE_LIST_BYTES = 200_000
TEMPLATE = Path(__file__).resolve().parent / "data" / "price_list_template.csv"
DETAIL_KEYS = ["prepared_for", "name", "phone", "email", "address", "registration", "variant", "fuel",
               "odometer_km", "insurer", "policy_no", "claim_no", "incident_date", "incident_place",
               "description", "preparer_name", "preparer_org", "preparer_phone"]


def load_and_forget(path: str) -> np.ndarray:
    """Decode an upload to RGB in memory (EXIF orientation applied, all metadata dropped), then delete it."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.array(im.convert("RGB"))
    finally:
        _forget(path)
    return rgb


def _forget(path) -> None:
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


REPORT_DIR_PREFIX = "r_"
REPORT_MAX_AGE_S = 900


def report_root() -> Path:
    """A folder of our own under the temp dir, so the purge never touches other programs' files."""
    root = Path(tempfile.gettempdir()) / "autoclaim_reports"
    root.mkdir(parents=True, exist_ok=True)
    return root


def purge_old_reports(max_age_s: float = REPORT_MAX_AGE_S, root: str | None = None) -> int:
    """Delete report temp folders older than max_age_s. Gradio's delete_cache cleans only its own cached copy,
    so the originals (which hold the customer's details) are removed here. Returns the number deleted."""
    import shutil
    import time

    cutoff = time.time() - max_age_s
    n = 0
    for d in Path(root or report_root()).glob(REPORT_DIR_PREFIX + "*"):
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            pass
    return n


def vehicle_key(make: str | None, model: str | None) -> str | None:
    v = pricing.vehicles().get(model or "")
    return model if v is not None and v.make == make else None


def model_choices(make):
    return gr.update(choices=pricing.models_of(make) if make else [], value=None)


def model_note(make, model) -> str:
    key = vehicle_key(make, model)
    if not key:
        return ""
    v = pricing.vehicles()[key]
    if v.price_source == "catalogue":
        return f"Prices: AutoClaim catalogue rows for the {v.model}."
    seg = pricing.segments()[v.segment]
    parts = [part.replace("_", " ") for model_id, part, action in pricing.load_catalogue()
             if model_id == key and action == "replace"]
    coverage = f"Model-specific replacement estimates for {', '.join(sorted(parts))}. " if parts else ""
    return (coverage + f"Missing prices use a **segment estimate** from {' & '.join(seg['anchors'])}, "
            "widened by 10%. Fitting and paint may be estimated. Check variant and fitment.")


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
        if rec.get("side") is None or (isinstance(rec.get("side"), float) and np.isnan(rec["side"])):
            rec["side"] = ""
        if str(rec.get("part", "")) not in SIDED_PARTS:  # a bonnet or bumper has no left/right
            rec["side"] = ""
        out.append(rec)
    return out


def total_md(items: list[dict], vkey: str | None, price_list: dict | None, problems: list[str] | None = None) -> str:
    if not vkey:
        return "Pick the make and model to see prices."
    catalogue, label = pricing.catalogue_snapshot()
    lo, hi = price_items(items, vkey, price_list, catalogue=catalogue)
    unpriced = [str(it["item"]) for it in items if str(it.get("price_basis", "")).startswith("unpriced")]
    bases: dict[str, int] = {}
    for it in items:
        b = str(it.get("price_basis", "")).split(",")[0]
        bases[b] = bases.get(b, 0) + 1
    lines = [f"### Indicative estimate: {pricing.fmt_inr(lo)} – {pricing.fmt_inr(hi)} (incl. GST)",
             f"{len(items)} item(s) · sum of item ranges · price basis: "
             + (", ".join(f"{k} ×{v}" for k, v in sorted(bases.items())) or "-")]
    lines.append(f"Catalogue \u00b7 {label}")
    if unpriced:
        lines.append(f"⚠️ No price for item(s) {', '.join(unpriced)}; they add ₹0. Change part or operation.")
    for p in problems or []:
        lines.append(f"⚠️ {p}")
    return "\n\n".join(lines)


def load_price_list(path):
    """Read an uploaded price list CSV into memory (then delete the upload) for this session only."""
    if not path:
        return None, "No price list: catalogue and segment prices are used."
    try:
        if os.path.getsize(path) > MAX_PRICE_LIST_BYTES:
            return None, f"⚠️ Price list too large (max {MAX_PRICE_LIST_BYTES // 1000} KB)."
        raw = Path(path).read_bytes()
    finally:
        _forget(path)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "⚠️ Price list must be a UTF-8 CSV file."
    pl, problems = pricing.parse_price_list(text, set(parts.PARTS))
    msg = f"✅ Price list loaded for this session: {len(pl)} row(s)." if pl else "⚠️ No usable rows in the price list."
    if problems:
        msg += "\n\n" + "\n".join(f"- {p}" for p in problems[:10])
    return (pl or None), msg


def run_analysis(make, model, year, price_list, *imgs, request: gr.Request = None):
    try:
        return _run_analysis(make, model, year, price_list, *imgs, request=request)
    finally:
        for p in imgs:  # uploads never outlive the request, on success or on any error path
            _forget(p)


def _run_analysis(make, model, year, price_list, *imgs, request: gr.Request = None):
    vkey = vehicle_key(make, model)
    if not vkey:
        raise gr.Error("Pick the vehicle make and model.")
    try:
        year = int(year)
    except (TypeError, ValueError, OverflowError):
        raise gr.Error("Enter the vehicle year.")
    if not 1990 <= year <= THIS_YEAR + 1:
        raise gr.Error(f"Year must be between 1990 and {THIS_YEAR + 1}.")
    if not any(imgs):
        raise gr.Error("Upload at least one photo (up to 6).")
    key = client_ip(dict(request.headers) if request else None, request.client.host if request and request.client else None)
    try:  # only well-formed requests use up the quota
        ANALYZE_LIMIT.check(key, "analyses")
    except RateLimitExceeded as exc:
        raise gr.Error(str(exc))
    rgbs = []
    for i, path in enumerate(imgs, start=1):
        if not path:
            rgbs.append(None)
            continue
        try:
            rgbs.append(load_and_forget(path))
        except Exception:
            raise gr.Error(f"Photo {i} could not be read as an image (or it is too large).")

    res = analyze(rgbs, vkey, price_list)
    if not res.model_status.get("damage_model"):
        raise gr.Error("The damage model is not available right now. Please try again later.")

    photo_lines, gallery, overlays = [], [], []
    for p in res.photos:
        if p.quality.ok:
            status = f"✅ accepted · detected view: **{p.view}** · {p.n_damages} damage(s) found"
        else:
            status = "❌ " + p.quality.message()
        photo_lines.append(f"- **Photo {p.index}**: {status}  <small>sharpness {p.quality.blur_var:.0f}, "
                           f"brightness {p.quality.brightness:.0f}</small>")
        if p.overlay is not None:
            gallery.append((p.overlay, f"Photo {p.index} ({p.view})"))
        overlays.append(p.overlay)  # aligned with res.photos (None when rejected) so report captions keep numbers
    if not any(p.quality.ok for p in res.photos):
        photo_lines.append("\nNo photo passed the quality gate. Retake the photos and upload again.")
    elif not res.items:
        photo_lines.append("\nNo damage detected in accepted photos. You can add items manually below.")
    if not res.model_status.get("parts_model"):
        photo_lines.append("\nParts model unavailable: views and parts could not be detected; check each item.")

    v = pricing.vehicles()[vkey]
    state = {
        "vehicle": {"make": v.make, "model": v.model, "year": year},
        "photos": [{"photo": p.index, "view": p.view, "quality": p.quality.message(),
                    "sharpness": round(p.quality.blur_var, 1), "brightness": round(p.quality.brightness, 1),
                    "damages": p.n_damages} for p in res.photos],
        "overlays": [None if o is None else _small(o) for o in overlays],
        "model_status": res.model_status,
    }
    cleared = [None] * MAX_PHOTOS
    return ("\n".join(photo_lines), gallery, items_df(res.items), total_md(res.items, vkey, price_list),
            state, gr.update(choices=_item_choices(res.items), value=None), *cleared)


def _small(rgb: np.ndarray, side: int = 1100) -> np.ndarray:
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


def recompute(df, make, model, price_list):
    items = df_items(df)
    problems = _problems(items)
    summary = total_md(items, vehicle_key(make, model), price_list, problems)
    return items_df(items), summary


def pick_item(item_no, df):
    for it in df_items(df):
        if str(it["item"]) == str(item_no):
            return it["part"], it.get("side", ""), it["damage"], it["severity"], it["operation"]
    return (gr.update(),) * 5


def apply_edit(item_no, part, side, dmg, sev, op, df, make, model, price_list):
    items = df_items(df)
    if not item_no:
        raise gr.Error("Pick an item number first.")
    for it in items:
        if str(it["item"]) == str(item_no):
            it.update(part=part, side=side or "", damage=dmg, severity=sev, operation=op)
    return (*recompute(items_df(items), make, model, price_list),
            gr.update(choices=_item_choices(items), value=item_no))


def add_item(part, side, dmg, sev, op, df, make, model, price_list):
    items = df_items(df)
    if len(items) >= MAX_ITEMS:
        raise gr.Error("Too many items.")
    nxt = max([n for n in (_item_no(it["item"]) for it in items) if n is not None] + [0]) + 1
    sev = sev or "moderate"
    items.append({"item": nxt, "photo": "manual", "view": "", "part": part or parts.UNKNOWN, "side": side or "",
                  "damage": dmg or "dent", "severity": sev,
                  "operation": op or severity.default_operation(dmg or "dent", sev, part or ""), "confidence": ""})
    return (*recompute(items_df(items), make, model, price_list),
            gr.update(choices=_item_choices(items), value=str(nxt)))


def delete_item(item_no, df, make, model, price_list):
    items = [it for it in df_items(df) if str(it["item"]) != str(item_no)]
    return (*recompute(items_df(items), make, model, price_list),
            gr.update(choices=_item_choices(items), value=None))


def bind_views(items: list[dict], photos: list[dict]) -> list[dict]:
    """Each item's view is the one detected for its photo; a view typed or sent through the API is ignored.
    Items not tied to an analysed photo become manual items with no view."""
    detected = {str(p["photo"]): p.get("view", "") for p in photos or []}
    for it in items:
        ph = str(_item_no(it.get("photo")) or "")
        if ph in detected:
            it["photo"], it["view"] = int(ph), detected[ph]
        else:
            it["photo"], it["view"] = "manual", ""
    return items


def make_reports(df, make, model, price_list, state, *detail_values, request: gr.Request = None):
    if not state:
        raise gr.Error("Analyse the photos first.")
    vkey = vehicle_key(make, model)
    if not vkey:
        raise gr.Error("Pick the vehicle make and model.")
    key = client_ip(dict(request.headers) if request else None, request.client.host if request and request.client else None)
    try:
        REPORT_LIMIT.check(key, "reports")
    except RateLimitExceeded as exc:
        raise gr.Error(str(exc))
    if (make, model) != (state["vehicle"]["make"], state["vehicle"]["model"]):
        raise gr.Error("The vehicle has changed. Analyse its photos again before reporting.")
    if not any(img is not None for img in state["overlays"]):
        raise gr.Error("Upload a photo that passes the quality checks before reporting.")
    items = bind_views(df_items(df), state.get("photos"))
    problems = _problems(items)
    if problems:
        raise gr.Error("Fix the items table first: " + problems[0])
    details, dproblems = report.validate_details(dict(zip(DETAIL_KEYS, detail_values)))
    if dproblems:
        raise gr.Error("Report details: " + "; ".join(dproblems[:4]))
    catalogue, label = pricing.catalogue_snapshot()
    totals = price_items(items, vkey, price_list, catalogue=catalogue)
    v = pricing.vehicles()[vkey]
    vehicle = dict(state["vehicle"], make=v.make, model=v.model, catalogue=label)
    rep = report.build(details, vehicle, state["photos"], items, totals, state["model_status"])
    purge_old_reports()
    tmp = Path(tempfile.mkdtemp(prefix=REPORT_DIR_PREFIX, dir=report_root()))
    base = rep["report_id"]
    docx_path, pdf_path = tmp / f"{base}.docx", tmp / f"{base}.pdf"
    overlays = state.get("overlays")
    try:
        docx_path.write_bytes(report.to_docx(rep, overlays))
        pdf_path.write_bytes(report.to_pdf(rep, overlays))
    except Exception:
        docx_path.unlink(missing_ok=True)
        pdf_path.unlink(missing_ok=True)
        tmp.rmdir()
        raise
    return str(docx_path), str(pdf_path), f"✅ Report **{rep['report_id']}** ready: download the Word and PDF files."


CSS = ".disclaimer{border:2px solid #b45309;background:#fff7ed;color:#7c2d12;padding:10px 14px;border-radius:8px}"


_JANITOR_STARTED = False


def _start_report_janitor(every_s: float = 300) -> None:
    """Purge old reports every few minutes and on exit, however the app is started."""
    global _JANITOR_STARTED
    if _JANITOR_STARTED:
        return
    _JANITOR_STARTED = True
    import atexit
    import threading

    atexit.register(lambda: purge_old_reports(0))

    def loop():
        while True:
            purge_old_reports()
            threading.Event().wait(every_s)

    threading.Thread(target=loop, name="report-janitor", daemon=True).start()


def build_ui() -> gr.Blocks:
    _start_report_janitor()
    with gr.Blocks(title="AutoClaim AI: indicative car damage estimate", delete_cache=(120, 300)) as demo:
        gr.Markdown(f"# AutoClaim AI <small>v{__version__}</small>\nUpload up to 6 photos of a damaged car. "
                    "The view of each photo is detected automatically. You get the damage, the affected part "
                    "(with left/right), an indicative severity and an indicative repair cost range in INR, which "
                    "you can edit, and a **Word + PDF estimate report** for owners, dealers and insurers.")
        gr.HTML(f'<div class="disclaimer"><strong>{DISCLAIMER}</strong></div>')
        state = gr.State(None)
        price_list = gr.State(None)

        gr.Markdown("### 1. Vehicle and photos")
        with gr.Row():
            vmake = gr.Dropdown(pricing.MAKES, label="Make", value=None)
            vmodel = gr.Dropdown([], label="Model", value=None, allow_custom_value=True)  # checked by vehicle_key
            vyear = gr.Number(label="Year", value=None, precision=0, minimum=1990, maximum=THIS_YEAR + 1)
        price_note = gr.Markdown()
        img_inputs = []
        for row in range(2):
            with gr.Row():
                for col in range(3):
                    i = row * 3 + col + 1
                    img_inputs.append(gr.Image(type="filepath", image_mode=None, sources=["upload"], label=f"Photo {i}", height=200))
        with gr.Accordion("Optional: use your own price list (dealers and insurers)", open=False):
            gr.Markdown("Upload a CSV with columns `part, operation, min_inr, max_inr` (amounts in INR incl. GST; "
                        "optional `notes`). Matching items use your prices as given; the rest use the catalogue. "
                        f"Parts: `{', '.join(p for p in parts.PART_CHOICES if p != parts.UNKNOWN)}`. "
                        "Operations: `repair, paint, replace`. The file is read into memory for this session "
                        "only and is not stored.")
            with gr.Row():
                pl_file = gr.File(label="Price list (.csv)", file_types=[".csv"], type="filepath")
                gr.File(value=str(TEMPLATE), label="Template", interactive=False)
            pl_status = gr.Markdown("No price list: catalogue and segment prices are used.")
        run = gr.Button("Analyse photos", variant="primary")
        photo_status = gr.Markdown()
        gallery = gr.Gallery(label="Detected damage", columns=3, height="auto")

        gr.Markdown("### 2. Check the damage items\nEdit **part**, **side**, **damage**, **severity** or "
                    "**operation** in the table (or use the editor below). Severity is *indicative*.")
        table = gr.Dataframe(headers=ITEM_COLUMNS, value=items_df([]), interactive=True, wrap=True,
                             static_columns=[0, 1, 2, 8, 9, 10, 11], label="Items")
        with gr.Accordion("Edit, add or delete an item", open=False):
            with gr.Row():
                item_no = gr.Dropdown([], label="Item #", value=None)
                e_part = gr.Dropdown(parts.PART_CHOICES, label="Part", value=None)
                e_side = gr.Dropdown(SIDES, label="Side", value="")
                e_dmg = gr.Dropdown(damage.DAMAGE_CLASSES, label="Damage", value=None)
                e_sev = gr.Dropdown(severity.SEVERITIES, label="Severity", value=None)
                e_op = gr.Dropdown(pricing.OPERATIONS, label="Operation", value=None)
            with gr.Row():
                b_apply = gr.Button("Apply to item")
                b_add = gr.Button("Add as new item")
                b_del = gr.Button("Delete item", variant="stop")
        b_recompute = gr.Button("Recompute total")
        total = gr.Markdown()

        gr.Markdown("### 3. Report details\nFields marked * are required. Everything else is optional and only "
                    "is included in temporary Word and PDF downloads. Download them before the cache expires.")
        with gr.Group():
            d_for = gr.Radio(report.REPORT_FOR, value=report.REPORT_FOR[0], label="Report prepared for")
            with gr.Row():
                d_name = gr.Textbox(label="Customer name *", max_length=80)
                d_phone = gr.Textbox(label="Mobile number *", placeholder="98765 43210", max_length=20)
                d_email = gr.Textbox(label="Email", placeholder="name@example.com", max_length=120)
                d_addr = gr.Textbox(label="Address / city", max_length=160)
            with gr.Row():
                d_reg = gr.Textbox(label="Registration no.", placeholder="MH12AB1234", max_length=16)
                d_variant = gr.Textbox(label="Variant / trim", max_length=60)
                d_fuel = gr.Dropdown(report.FUELS, label="Fuel", value="")
                d_odo = gr.Textbox(label="Odometer (km)", max_length=9)
            with gr.Row():
                d_ins = gr.Textbox(label="Insurer", max_length=80)
                d_pol = gr.Textbox(label="Policy no.", max_length=40)
                d_claim = gr.Textbox(label="Claim no.", max_length=40)
                d_date = gr.Textbox(label="Date of incident", placeholder="YYYY-MM-DD", max_length=10)
                d_place = gr.Textbox(label="Place of incident", max_length=80)
            d_desc = gr.Textbox(label="Description of the incident", lines=2, max_length=400)
            with gr.Row():
                d_prep = gr.Textbox(label="Prepared by (name)", max_length=80)
                d_org = gr.Textbox(label="Organisation (dealer / workshop / insurer)", max_length=80)
                d_pphone = gr.Textbox(label="Contact number", max_length=20)
        details = [d_for, d_name, d_phone, d_email, d_addr, d_reg, d_variant, d_fuel, d_odo, d_ins, d_pol,
                   d_claim, d_date, d_place, d_desc, d_prep, d_org, d_pphone]
        b_report = gr.Button("Build Word + PDF report", variant="primary")
        rep_status = gr.Markdown()
        with gr.Row():
            f_docx = gr.File(label="Word report (.docx)")
            f_pdf = gr.File(label="PDF report")
        gr.Markdown("Photos are processed in memory with EXIF metadata dropped. Temporary files are cleaned periodically. The "
                    "upload slots are cleared after analysis. Catalogue prices are partly public-source and partly "
                    "assumptions; models without their own rows use a segment estimate. **Not validated.**")

        # Invalidate the old report when the analysis inputs change.
        def reset_analysis():
            return None, None, None, "Analyse again after changing the vehicle or photos."

        for component in [vmake, vmodel, vyear, *img_inputs]:
            component.input(reset_analysis, None, [state, f_docx, f_pdf, rep_status], api_visibility="private")
        vmake.change(model_choices, vmake, vmodel)
        vmodel.change(model_note, [vmake, vmodel], price_note)
        vmodel.change(recompute, [table, vmake, vmodel, price_list], [table, total])
        pl_file.upload(load_price_list, pl_file, [price_list, pl_status]).then(
            recompute, [table, vmake, vmodel, price_list], [table, total])
        pl_file.clear(lambda: (None, "No price list: catalogue and segment prices are used."), None,
                      [price_list, pl_status]).then(recompute, [table, vmake, vmodel, price_list], [table, total])
        run.click(run_analysis, [vmake, vmodel, vyear, price_list, *img_inputs],
                  [photo_status, gallery, table, total, state, item_no, *img_inputs], concurrency_limit=2)
        b_recompute.click(recompute, [table, vmake, vmodel, price_list], [table, total])
        table.input(recompute, [table, vmake, vmodel, price_list], [table, total])
        item_no.change(pick_item, [item_no, table], [e_part, e_side, e_dmg, e_sev, e_op])
        b_apply.click(apply_edit, [item_no, e_part, e_side, e_dmg, e_sev, e_op, table, vmake, vmodel, price_list],
                      [table, total, item_no])
        b_add.click(add_item, [e_part, e_side, e_dmg, e_sev, e_op, table, vmake, vmodel, price_list],
                    [table, total, item_no])
        b_del.click(delete_item, [item_no, table, vmake, vmodel, price_list], [table, total, item_no])
        b_report.click(make_reports, [table, vmake, vmodel, price_list, state, *details],
                       [f_docx, f_pdf, rep_status], concurrency_limit=2)
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2, max_size=32).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        max_file_size="15mb", css=CSS, show_error=True,
    )
