"""Customer-facing reports: Word (.docx) and PDF, built from one report dict. No JSON or HTML output.

The report is laid out for three kinds of reader: a vehicle owner, a dealer or workshop, and an insurer or
surveyor. Sections: header (report number, date), disclaimer, customer, vehicle, claim / incident,
estimate summary, damage items, photos, notes, sign-off.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import secrets
from dataclasses import dataclass

import cv2
import numpy as np

from . import DISCLAIMER, __version__

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), "IST")
REPORT_FOR = ["Vehicle owner", "Dealer / workshop", "Insurer / surveyor"]
FUELS = ["", "Petrol", "Diesel", "CNG", "Electric", "Hybrid"]
BRAND = "AutoClaim AI"
TITLE = "Vehicle Damage Assessment: Indicative Repair Estimate"
CATALOGUE_NOTICE = (
    "Prices are indicative ranges including 18 % GST. They come from a price list uploaded with this "
    "report where marked 'your price list'; otherwise from the AutoClaim catalogue (public sources where "
    "marked 'sourced', otherwise 'assumption'), or for models without their own rows from comparable "
    "models of the same segment ('segment estimate'). The catalogue has not been validated against "
    "workshop invoices."
)
SEVERITY_NOTICE = ("Severity is a rule-based indication from the damage type and the damaged area relative to "
                   "the part. It is not an assessor's grading.")
VIEW_NOTICE = ("The view of each photo (front, rear, side or three-quarter) and the left/right side of each part "
               "are worked out from the car parts the model detects; nothing is typed in. Side is indicative.")


# ----------------------------------------------------------------------------------------------- details

@dataclass
class Field:
    key: str
    label: str
    required: bool = False
    max_len: int = 80


FIELDS = {
    "customer": [Field("name", "Customer name", True), Field("phone", "Mobile number", True, 20),
                 Field("email", "Email", False, 120), Field("address", "Address / city", False, 160)],
    "vehicle": [Field("registration", "Registration no.", False, 16), Field("variant", "Variant / trim", False, 60),
                Field("fuel", "Fuel", False, 12), Field("odometer_km", "Odometer (km)", False, 9)],
    "claim": [Field("insurer", "Insurer", False, 80), Field("policy_no", "Policy no.", False, 40),
              Field("claim_no", "Claim no.", False, 40), Field("incident_date", "Date of incident", False, 10),
              Field("incident_place", "Place of incident", False, 80),
              Field("description", "Description", False, 400)],
    "preparer": [Field("preparer_name", "Prepared by", False, 80), Field("preparer_org", "Organisation", False, 80),
                 Field("preparer_phone", "Contact", False, 20)],
}
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
REG_RE = re.compile(r"^([A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}|\d{2}BH\d{4}[A-Z]{1,2})$")


def normalise_phone(v: str) -> str | None:
    digits = re.sub(r"\D", "", v)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10 and digits[0] in "6789":
        return f"+91 {digits[:5]} {digits[5:]}"
    return None


def validate_details(raw: dict, this_year: int | None = None) -> tuple[dict, list[str]]:
    """Clean the form values. Returns (details, problems); problems block the report."""
    this_year = this_year or dt.date.today().year
    d: dict = {}
    problems: list[str] = []
    for fields in FIELDS.values():
        for f in fields:
            v = str(raw.get(f.key) or "").strip()
            v = clean_text(v)  # control characters break Word/PDF
            if len(v) > f.max_len:
                problems.append(f"{f.label}: at most {f.max_len} characters")
                v = v[:f.max_len]
            if f.required and not v:
                problems.append(f"{f.label} is required")
            d[f.key] = v
    if d["phone"]:
        p = normalise_phone(d["phone"])
        if p is None:
            problems.append("Mobile number: enter a 10-digit Indian mobile number (with or without +91)")
        else:
            d["phone"] = p
    if d["preparer_phone"]:
        p = normalise_phone(d["preparer_phone"])
        if p is not None:
            d["preparer_phone"] = p
    if d["email"] and not EMAIL_RE.match(d["email"]):
        problems.append("Email: not a valid address")
    if d["registration"]:
        reg = re.sub(r"[\s-]", "", d["registration"]).upper()
        if not REG_RE.match(reg):
            problems.append("Registration no.: use the format MH12AB1234 (or 22BH1234AB)")
        d["registration"] = reg
    if d["odometer_km"]:
        try:
            km = int(float(d["odometer_km"].replace(",", "")))
            if not 0 <= km <= 2_000_000:
                raise ValueError
            d["odometer_km"] = f"{km:,}"
        except ValueError:
            problems.append("Odometer: a whole number of km")
    if d["fuel"] and d["fuel"] not in FUELS:
        problems.append(f"Fuel: one of {', '.join(f for f in FUELS if f)}")
    if d["incident_date"]:
        try:
            day = dt.date.fromisoformat(d["incident_date"])
            if day > dt.date.today() or day.year < 1990:
                raise ValueError
        except ValueError:
            problems.append("Date of incident: YYYY-MM-DD, not in the future")
    rf = str(raw.get("prepared_for") or REPORT_FOR[0])
    d["prepared_for"] = rf if rf in REPORT_FOR else REPORT_FOR[0]
    return d, problems


# ----------------------------------------------------------------------------------------------- content

def new_report_id(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(IST)
    return f"AC-{now:%Y%m%d}-{secrets.token_hex(3).upper()}"


def inr(v) -> str:
    """INR with Indian digit grouping, e.g. INR 1,23,456 (plain text: safe in every PDF font)."""
    n = int(round(float(v or 0)))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return ("-" if n < 0 else "") + "INR " + s


_BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def clean_text(v):
    """Strip characters Word (XML) cannot hold: C0 controls except tab/newline, lone surrogates, U+FFFE/U+FFFF."""
    return _BAD_XML.sub("", v) if isinstance(v, str) else v


def _clean(obj):
    if isinstance(obj, dict):
        return {clean_text(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clean(v) for v in obj)
    return clean_text(obj)


def build(details: dict, vehicle: dict, photos: list[dict], items: list[dict], totals: tuple[int, int],
          model_status: dict, report_id: str | None = None, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(IST)
    details, vehicle, photos, items = _clean(details), _clean(vehicle), _clean(photos), _clean(items)
    unpriced = [it.get("item") for it in items if str(it.get("price_basis", "")).startswith("unpriced")]
    bases = sorted({str(it.get("price_basis", "")).split(",")[0] for it in items if it.get("price_basis")})
    return {
        "report_id": report_id or new_report_id(now),
        "generated": now.strftime("%d %b %Y, %H:%M IST"),
        "app_version": __version__,
        "details": details,
        "vehicle": vehicle,
        "photos": photos,
        "items": items,
        "estimate": {"min": int(totals[0]), "max": int(totals[1]), "unpriced": unpriced, "bases": bases},
        "models": model_status,
    }


def _captioned(rep: dict, overlays) -> list[tuple[str, np.ndarray]]:
    """Overlays are aligned with rep["photos"] (None for a rejected photo), so captions keep the real photo number."""
    out = []
    for i, img in enumerate(overlays or []):
        if img is None:
            continue
        ph = rep["photos"][i] if i < len(rep["photos"]) else {"photo": i + 1, "view": ""}
        view = f" ({ph['view']})" if ph.get("view") else ""
        out.append((f"Photo {ph.get('photo', i + 1)}{view}", img))
    return out


def _part_label(it: dict) -> str:
    part = str(it.get("part", "")).replace("_", " ")
    side = str(it.get("side", "") or "").strip()
    return f"{part} ({side})" if side and side.lower() not in ("nan", "none") else part


def _sections(rep: dict) -> dict:
    d, v = rep["details"], rep["vehicle"]
    veh_name = f"{v.get('make', '')} {v.get('model', '')}".strip()
    return {
        "customer": [("Customer name", d.get("name")), ("Mobile number", d.get("phone")),
                     ("Email", d.get("email")), ("Address / city", d.get("address"))],
        "vehicle": [("Make and model", veh_name), ("Variant / trim", d.get("variant")),
                    ("Year", str(v.get("year", ""))), ("Registration no.", d.get("registration")),
                    ("Fuel", d.get("fuel")), ("Odometer (km)", d.get("odometer_km"))],
        "claim": [("Report for", d.get("prepared_for")), ("Insurer", d.get("insurer")),
                  ("Policy no.", d.get("policy_no")), ("Claim no.", d.get("claim_no")),
                  ("Date of incident", d.get("incident_date")), ("Place of incident", d.get("incident_place"))],
    }


ITEM_HEADERS = ["#", "Photo", "View", "Part", "Damage", "Severity*", "Action", "Estimate range", "Price basis"]


def _item_rows(rep: dict) -> list[list[str]]:
    rows = []
    for it in rep["items"]:
        rows.append([str(it.get("item", "")), str(it.get("photo", "")), str(it.get("view", "")),
                     _part_label(it), str(it.get("damage", "")).replace("_", " "), str(it.get("severity", "")),
                     str(it.get("operation", "")),
                     f"{inr(it.get('min_inr', 0))} to {inr(it.get('max_inr', 0))}",
                     str(it.get("price_basis", ""))])
    return rows


def _jpeg(rgb: np.ndarray, max_side: int = 1100) -> bytes:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else b""


def _notes(rep: dict) -> list[str]:
    notes = [DISCLAIMER, CATALOGUE_NOTICE, SEVERITY_NOTICE, VIEW_NOTICE]
    if rep["vehicle"].get("catalogue"):
        notes.insert(1, "Pricing reference - " + rep["vehicle"]["catalogue"] + ". Session rates override matching items.")
    if rep["estimate"]["unpriced"]:
        notes.append("Not priced (adds INR 0 to the total): item(s) "
                     + ", ".join(map(str, rep["estimate"]["unpriced"])) + ".")
    if not rep["models"].get("parts_model", True):
        notes.append("The parts model was unavailable; parts were set from the view and should be checked.")
    notes.append("Photo and report files are temporary. Save your copy securely. "
                 "Variant, trim, paint type and city are not used in pricing.")
    return notes


# ----------------------------------------------------------------------------------------------- Word

NAVY = (0x1F, 0x3A, 0x5F)
AMBER_BG = "FFF4E5"
HEAD_BG = "1F3A5F"
ZEBRA = "F3F6FA"


def to_docx(rep: dict, overlays: list[np.ndarray] | None = None) -> bytes:
    from docx import Document
    from docx.enum.section import WD_ORIENT  # noqa: F401
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    def shade(cell, hex_fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_fill)
        tcPr.append(shd)

    def cell_text(cell, text, bold=False, size=9, color=None, align=None):
        cell.text = ""
        p = cell.paragraphs[0]
        r = p.add_run(str(text or "-"))
        r.bold, r.font.size = bold, Pt(size)
        if color:
            r.font.color.rgb = RGBColor(*color)
        if align:
            p.alignment = align
        p.paragraph_format.space_after = Pt(1)

    def heading(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True  # never leave a heading alone at the bottom of a page
        r = p.add_run(text.upper())
        r.bold, r.font.size = True, Pt(11)
        r.font.color.rgb = RGBColor(*NAVY)
        pPr = p._p.get_or_add_pPr()
        bdr = OxmlElement("w:pBdr")
        b = OxmlElement("w:bottom")
        for k, val in (("w:val", "single"), ("w:sz", "8"), ("w:space", "1"), ("w:color", HEAD_BG)):
            b.set(qn(k), val)
        bdr.append(b)
        pPr.append(bdr)

    def kv_table(pairs):
        n = (len(pairs) + 1) // 2
        t = doc.add_table(rows=n, cols=4)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, (k, v) in enumerate(pairs):
            r, c = i % n, (i // n) * 2
            cell_text(t.cell(r, c), k, bold=True, size=8.5, color=NAVY)
            shade(t.cell(r, c), ZEBRA)
            cell_text(t.cell(r, c + 1), v, size=9)
        for row in t.rows:
            for j, w in enumerate((Cm(3.4), Cm(5.2), Cm(3.4), Cm(5.2))):
                row.cells[j].width = w
        return t

    def add_field(run, instr):
        f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
        f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
        run._r.append(f1); run._r.append(it); run._r.append(f2)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(1.8))
    sec.top_margin, sec.bottom_margin = Cm(1.5), Cm(1.5)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)

    # footer: report number and page x of y
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run(f"{BRAND} v{rep['app_version']}  |  Report {rep['report_id']}  |  Page ")
    fr.font.size = Pt(8)
    r = fp.add_run(); r.font.size = Pt(8); add_field(r, "PAGE")
    r = fp.add_run(" of "); r.font.size = Pt(8)
    r = fp.add_run(); r.font.size = Pt(8); add_field(r, "NUMPAGES")

    # header band
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    left, right = t.cell(0, 0), t.cell(0, 1)
    shade(left, HEAD_BG); shade(right, HEAD_BG)
    left.text = ""
    p = left.paragraphs[0]
    r = p.add_run(BRAND + "\n"); r.bold, r.font.size = True, Pt(16); r.font.color.rgb = RGBColor(255, 255, 255)
    r = p.add_run(TITLE); r.font.size = Pt(10.5); r.font.color.rgb = RGBColor(0xDB, 0xE6, 0xF2)
    right.text = ""
    p = right.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for line, bold in ((f"Report no. {rep['report_id']}", True), (rep["generated"], False),
                       (f"For: {rep['details'].get('prepared_for', '')}", False)):
        r = p.add_run(line + "\n"); r.bold = bold; r.font.size = Pt(9); r.font.color.rgb = RGBColor(255, 255, 255)
    left.width, right.width = Cm(11), Cm(6.4)

    # disclaimer
    t = doc.add_table(rows=1, cols=1)
    shade(t.cell(0, 0), AMBER_BG)
    cell_text(t.cell(0, 0), "INDICATIVE ESTIMATE ONLY. " + DISCLAIMER, bold=True, size=9, color=(0x7C, 0x2D, 0x12))

    sections = _sections(rep)
    heading("1. Customer details"); kv_table(sections["customer"])
    heading("2. Vehicle details"); kv_table(sections["vehicle"])
    heading("3. Claim / incident details"); kv_table(sections["claim"])
    desc = rep["details"].get("description")
    if desc:
        p = doc.add_paragraph(); r = p.add_run("Description: "); r.bold = True; p.add_run(desc)

    heading("4. Estimate summary")
    est = rep["estimate"]
    t = doc.add_table(rows=1, cols=3)
    t.style = "Table Grid"
    vals = [("Indicative repair estimate (incl. GST)", f"{inr(est['min'])} to {inr(est['max'])}"),
            ("Damage items", str(len(rep["items"]))),
            ("Price basis", ", ".join(est["bases"]) or "-")]
    for j, (k, v) in enumerate(vals):
        c = t.cell(0, j); shade(c, ZEBRA); c.text = ""
        p = c.paragraphs[0]
        r = p.add_run(k + "\n"); r.font.size = Pt(8); r.font.color.rgb = RGBColor(*NAVY)
        r = p.add_run(v); r.bold = True; r.font.size = Pt(13 if j == 0 else 11)
    t.cell(0, 0).width, t.cell(0, 1).width, t.cell(0, 2).width = Cm(8), Cm(3.4), Cm(6)

    heading("5. Damage items")
    rows = _item_rows(rep)
    t = doc.add_table(rows=1 + max(1, len(rows)), cols=len(ITEM_HEADERS))
    t.style = "Table Grid"
    for j, h in enumerate(ITEM_HEADERS):
        cell_text(t.cell(0, j), h, bold=True, size=8, color=(255, 255, 255)); shade(t.cell(0, j), HEAD_BG)
    if rows:
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                cell_text(t.cell(i, j), val, size=8)
                if i % 2 == 0:
                    shade(t.cell(i, j), ZEBRA)
    else:
        m = t.cell(1, 0).merge(t.cell(1, len(ITEM_HEADERS) - 1)); cell_text(m, "No damage items.", size=9)
    widths = (0.7, 1.1, 1.7, 2.6, 1.8, 1.5, 1.6, 3.2, 3.2)
    t.autofit = False
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for col, width in zip(t.columns, widths):
        col.width = Cm(width)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, w in enumerate(widths):
            row.cells[j].width = Cm(w)
    p = doc.add_paragraph(); r = p.add_run("* Severity is indicative (rule-based), not an assessor's grading.")
    r.italic = True; r.font.size = Pt(8)

    doc.add_page_break()
    heading("6. Photos")
    ph_lines = [f"Photo {p_['photo']}: {p_['view']} view, {p_['quality']}, {p_['damages']} damage item(s)"
                for p_ in rep["photos"]]
    for line in ph_lines:
        doc.add_paragraph(line, style="List Bullet")
    imgs = _captioned(rep, overlays)
    if imgs:
        t = doc.add_table(rows=(len(imgs) + 1) // 2, cols=2)
        for i, (caption, img) in enumerate(imgs):
            c = t.cell(i // 2, i % 2); c.text = ""
            p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            width = min(8.2, 9.5 * img.shape[1] / img.shape[0])
            p.add_run().add_picture(io.BytesIO(_jpeg(img)), width=Cm(width))
            cap = c.add_paragraph(caption); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].font.size = Pt(8)

    heading("7. Notes and assumptions")
    for n in _notes(rep):
        p = doc.add_paragraph(n, style="List Bullet")
        for r in p.runs:
            r.font.size = Pt(8.5)

    heading("8. Sign-off")
    d = rep["details"]
    t = doc.add_table(rows=2, cols=2)
    t.style = "Table Grid"
    prep = ", ".join(x for x in (d.get("preparer_name"), d.get("preparer_org"), d.get("preparer_phone")) if x) or "-"
    cell_text(t.cell(0, 0), "Prepared by", bold=True, size=8.5, color=NAVY); shade(t.cell(0, 0), ZEBRA)
    cell_text(t.cell(0, 1), "Customer acknowledgement", bold=True, size=8.5, color=NAVY); shade(t.cell(0, 1), ZEBRA)
    cell_text(t.cell(1, 0), f"{prep}\n\n\nSignature and stamp: ____________________\nDate: ____________", size=9)
    cell_text(t.cell(1, 1), f"{d.get('name') or '-'}\n\n\nSignature: ____________________\nDate: ____________",
              size=9)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------------------------- PDF

def to_pdf(rep: dict, overlays: list[np.ndarray] | None = None) -> bytes:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    navy = colors.Color(*(c / 255 for c in NAVY))
    zebra = colors.HexColor("#" + ZEBRA)
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=8.5, leading=10.5)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=9)
    bold = ParagraphStyle("bold", parent=body, fontName="Helvetica-Bold", textColor=navy)
    h = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=10.5, textColor=navy,
                       spaceBefore=9, spaceAfter=4, keepWithNext=1)
    white = ParagraphStyle("white", parent=body, textColor=colors.white)
    white_r = ParagraphStyle("white_r", parent=white, alignment=TA_RIGHT)
    title = ParagraphStyle("title", parent=white, fontName="Helvetica-Bold", fontSize=15, leading=18)

    def P(text, style=body):
        return Paragraph(escape(str(text if text not in (None, "") else "-")).replace("\n", "<br/>"), style)

    def section(text):
        rule = Table([[""]], colWidths=[17.4 * cm], rowHeights=[1.2],
                     style=[("LINEABOVE", (0, 0), (-1, -1), 1, navy)])
        rule.keepWithNext = True  # never leave a heading alone at the bottom of a page
        return [Paragraph(escape(text.upper()), h), rule]

    def kv(pairs):
        n = (len(pairs) + 1) // 2
        data = []
        for r in range(n):
            row = []
            for c in range(2):
                i = c * n + r
                row += [P(pairs[i][0], bold), P(pairs[i][1])] if i < len(pairs) else ["", ""]
            data.append(row)
        t = Table(data, colWidths=[3.2 * cm, 5.5 * cm, 3.2 * cm, 5.5 * cm])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3E0")),
                               ("BACKGROUND", (0, 0), (0, -1), zebra), ("BACKGROUND", (2, 0), (2, -1), zebra),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    story = []
    head = Table([[Paragraph(f"{BRAND}<br/><font size=9.5>{escape(TITLE)}</font>", title),
                   Paragraph(f"<b>Report no. {escape(rep['report_id'])}</b><br/>{escape(rep['generated'])}<br/>"
                             f"For: {escape(rep['details'].get('prepared_for', ''))}", white_r)]],
                 colWidths=[11 * cm, 6.4 * cm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), navy), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [head, Spacer(1, 6)]
    disc = Table([[Paragraph("<b>INDICATIVE ESTIMATE ONLY.</b> " + escape(DISCLAIMER),
                             ParagraphStyle("d", parent=body, textColor=colors.HexColor("#7C2D12")))]],
                 colWidths=[17.4 * cm])
    disc.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#" + AMBER_BG)),
                              ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#B45309"))]))
    story.append(disc)

    s = _sections(rep)
    story += section("1. Customer details") + [kv(s["customer"])]
    story += section("2. Vehicle details") + [kv(s["vehicle"])]
    story += section("3. Claim / incident details") + [kv(s["claim"])]
    if rep["details"].get("description"):
        story += [Spacer(1, 3), Paragraph("<b>Description:</b> " + escape(rep["details"]["description"]), body)]

    est = rep["estimate"]
    summ = Table([[Paragraph("Indicative repair estimate (incl. GST)<br/><font size=13><b>"
                             f"{escape(inr(est['min']))} to {escape(inr(est['max']))}</b></font>", body),
                   Paragraph(f"Damage items<br/><font size=12><b>{len(rep['items'])}</b></font>", body),
                   Paragraph("Price basis<br/><b>" + escape(", ".join(est["bases"]) or "-") + "</b>", body)]],
                 colWidths=[8 * cm, 3.4 * cm, 6 * cm])
    summ.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), zebra),
                              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3E0")),
                              ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += section("4. Estimate summary") + [summ]

    rows = _item_rows(rep)
    hdr = [Paragraph(f"<b>{escape(x)}</b>", ParagraphStyle("th", parent=small, textColor=colors.white))
           for x in ITEM_HEADERS]
    data = [hdr] + ([[P(v, small) for v in r] for r in rows] or [[P("No damage items.", small)] + [""] * 8])
    widths = [0.6, 1.1, 1.8, 2.4, 1.6, 1.6, 1.6, 3.3, 3.4]
    it = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), navy), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3E0")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
             ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    style += [("BACKGROUND", (0, i), (-1, i), zebra) for i in range(2, len(data), 2)]
    if not rows:
        style.append(("SPAN", (0, 1), (-1, 1)))
    it.setStyle(TableStyle(style))
    story += section("5. Damage items") + [it, Spacer(1, 2),
                                           P("* Severity is indicative (rule-based), not an assessor's grading.", small)]

    from reportlab.platypus import PageBreak
    story.append(PageBreak())
    story += section("6. Photos")
    story.append(ListFlowable([ListItem(P(f"Photo {p['photo']}: {p['view']} view, {p['quality']}, "
                                          f"{p['damages']} damage item(s)"), leftIndent=10)
                               for p in rep["photos"]], bulletType="bullet", start="•", bulletFontName="Helvetica",
                              bulletFontSize=8, leftIndent=12, bulletOffsetY=-1))
    imgs = _captioned(rep, overlays)
    if imgs:
        cells = []
        for caption, img in imgs:
            jb = _jpeg(img)
            ir = ImageReader(io.BytesIO(jb))
            iw, ih = ir.getSize()
            wdt = min(8.3 * cm, 9.5 * cm * iw / ih)
            cells.append([RLImage(io.BytesIO(jb), width=wdt, height=wdt * ih / iw), P(caption, small)])
        grid = [[cells[i], cells[i + 1] if i + 1 < len(cells) else ""] for i in range(0, len(cells), 2)]
        story.append(Table(grid, colWidths=[8.7 * cm, 8.7 * cm],
                           style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))

    notes = ListFlowable([ListItem(P(n, small), leftIndent=10) for n in _notes(rep)],
                         bulletType="bullet", start="•", bulletFontName="Helvetica",
                         bulletFontSize=7, leftIndent=12, bulletOffsetY=0)
    story.append(KeepTogether(section("7. Notes and assumptions") + [notes]))  # short: keep with its heading

    d = rep["details"]
    prep = ", ".join(x for x in (d.get("preparer_name"), d.get("preparer_org"), d.get("preparer_phone")) if x) or "-"
    sign = Table([[P("Prepared by", bold), P("Customer acknowledgement", bold)],
                  [P(f"{prep}\n\n\nSignature and stamp: ____________________\nDate: ____________"),
                   P(f"{d.get('name') or '-'}\n\n\nSignature: ____________________\nDate: ____________")]],
                 colWidths=[8.7 * cm, 8.7 * cm])
    sign.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3E0")),
                              ("BACKGROUND", (0, 0), (-1, 0), zebra)]))
    story += [KeepTogether(section("8. Sign-off") + [sign])]

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawCentredString(A4[0] / 2, 1.0 * cm, f"{BRAND} v{rep['app_version']}  |  Report {rep['report_id']}"
                                                      f"  |  Page {doc_.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.6 * cm, title=f"{TITLE} {rep['report_id']}", author=BRAND,
                      subject="Indicative estimate").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
