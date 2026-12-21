"""Offline unit tests for the core (no model weights needed)."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import DISCLAIMER, pricing, report, severity
from app.guard import RateLimiter, RateLimitExceeded, client_ip
from app.models import Instance
from app.parts import assign_part
from app.quality import check_quality

FIX = Path(__file__).parent / "fixtures"


def textured(h=600, w=800, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    for i in range(0, w, 40):
        cv2.line(img, (i, 0), (i, h), (20, 20, 20), 2)
    return img


# ---------- quality gate ----------
def test_quality_accepts_sharp_photo():
    r = check_quality(textured())
    assert r.ok, r.reasons


def test_quality_rejects_blur():
    blurred = cv2.GaussianBlur(textured(), (0, 0), 12)
    r = check_quality(blurred)
    assert not r.ok and any("blurry" in x for x in r.reasons)


def test_quality_rejects_dark_and_bright():
    dark = (textured() * 0.1).astype(np.uint8)
    bright = np.clip(textured().astype(int) + 200, 0, 255).astype(np.uint8)
    assert any("dark" in x for x in check_quality(dark).reasons)
    assert any("overexposed" in x for x in check_quality(bright).reasons)


def test_quality_rejects_tiny_image():
    assert any("resolution" in x for x in check_quality(textured(200, 250)).reasons)


def test_quality_real_fixture_passes():
    rgb = cv2.cvtColor(cv2.imread(str(FIX / "hitl_cc0_101.jpg")), cv2.COLOR_BGR2RGB)
    assert check_quality(rgb).ok


# ---------- severity ----------
@pytest.mark.parametrize("dmg,area,count,expected", [
    ("scratch", 0.05, 1, "minor"), ("scratch", 0.2, 1, "moderate"), ("scratch", 0.5, 1, "severe"),
    ("dent", 0.1, 1, "moderate"), ("dent", 0.3, 1, "severe"), ("dent", 0.01, 3, "moderate"),
    ("glass_shatter", 0.01, 1, "severe"), ("broken_lamp", 0.1, 1, "moderate"), ("broken_lamp", 0.6, 1, "severe"),
    ("flat_tyre", 0.2, 1, "moderate"),
])
def test_severity_rubric(dmg, area, count, expected):
    assert severity.grade(dmg, area, count) == expected


def test_relative_area_prefers_part():
    assert severity.relative_area(50, 10_000, 100) == 0.5
    assert severity.relative_area(50, 1_000, None) == 0.05


def test_default_operation():
    assert severity.default_operation("glass_shatter", "severe", "windshield") == "replace"
    assert severity.default_operation("scratch", "minor", "front_door") == "paint"
    assert severity.default_operation("dent", "moderate", "front_door") == "repair"
    assert severity.default_operation("dent", "severe", "fender") == "replace"


# ---------- pricing ----------
@pytest.fixture()
def mini_catalogue(tmp_path):
    p = tmp_path / "cat.csv"
    rows = [
        ["Swift", "front_door", "repair", 0, 0, 1000, 2000, 18, "assumption", "assumption", ""],
        ["Swift", "front_door", "paint", 0, 0, 2000, 3000, 18, "https://example.org/p", "sourced", ""],
        ["Swift", "front_door", "replace", 8000, 10000, 1000, 1500, 18, "assumption", "assumption", ""],
        ["Swift", "headlamp", "replace", 4000, 6000, 300, 500, 18, "https://example.org/h", "sourced", ""],
    ]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(pricing.REQUIRED_COLUMNS)
        w.writerows(rows)
    return pricing.load_catalogue(str(p))


def test_quote_adds_refinish_for_painted_panels(mini_catalogue):
    q = pricing.quote("Swift", "front_door", "repair", mini_catalogue)
    assert (q.min_inr, q.max_inr) == (round(3000 * 1.18), round(5000 * 1.18))
    assert not q.sourced  # repair row is an assumption


def test_quote_lamp_and_total(mini_catalogue):
    q1 = pricing.quote("Swift", "headlamp", "replace", mini_catalogue)
    assert q1.sourced and q1.min_inr == round(4300 * 1.18)
    q2 = pricing.quote("Swift", "front_door", "paint", mini_catalogue)
    assert pricing.total([q1, q2]) == (q1.min_inr + q2.min_inr, q1.max_inr + q2.max_inr)


def test_quote_missing_is_unpriced(mini_catalogue):
    q = pricing.quote("Nexon", "roof", "replace", mini_catalogue)
    assert not q.priced and q.min_inr == 0


def test_fmt_inr():
    assert pricing.fmt_inr(1234567) == "₹12,34,567"
    assert pricing.fmt_inr(999) == "₹999"
    assert pricing.fmt_inr(100000) == "₹1,00,000"


def test_real_catalogue_schema():
    path = pricing.CATALOGUE
    if not path.exists():
        pytest.skip("catalogue not generated yet")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for r in rows:
        assert r["model"] in pricing.MODELS
        assert r["operation"] in pricing.OPERATIONS
        assert r["source_status"] in {"sourced", "assumption"}
        if r["source_status"] == "sourced":
            assert r["source_url"].startswith("http")
        else:
            assert r["source_url"] == "assumption"
        assert float(r["parts_min_inr"]) <= float(r["parts_max_inr"])
        assert float(r["labour_min_inr"]) <= float(r["labour_max_inr"])
    keys = {(r["model"], r["part"], r["operation"]) for r in rows}
    assert len(keys) == len(rows), "duplicate catalogue keys"
    for m in pricing.CATALOGUE_MODELS:  # every catalogue model must price the common items
        for k in [("front_bumper", "repair"), ("front_bumper", "paint"), ("headlamp", "replace"), ("tyre", "replace")]:
            assert (m, *k) in keys, (m, k)


# ---------- parts assignment ----------
def _inst(label, y0, y1, x0, x1, h=100, w=100):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return Instance(label, 0.9, m, (x0, y0, x1, y1))


def test_assign_part_largest_overlap():
    dmg = _inst("dent", 40, 60, 40, 60)
    parts_ = [_inst("Front-door", 0, 50, 0, 100), _inst("Fender", 45, 100, 0, 100)]
    part, frac, inst = assign_part(dmg, parts_)
    assert part == "fender" and inst is parts_[1] and frac == pytest.approx(0.75)


def test_assign_part_none_and_tyre_mapping():
    assert assign_part(_inst("dent", 0, 10, 0, 10), [])[0] == "unknown"
    part, _, _ = assign_part(_inst("flat_tyre", 50, 80, 50, 80), [_inst("Front-wheel", 40, 90, 40, 90)])
    assert part == "tyre"


# ---------- report ----------
def _details(**kw):
    d = {"name": "Asha <b>Rao</b>", "phone": "098765 43210", "email": "asha@example.com",
         "registration": "ka-01-ab-1234", "odometer_km": "12000", "incident_date": "2026-01-05"}
    d.update(kw)
    return d


def test_validate_details_normalises_and_rejects():
    d, problems = report.validate_details(_details())
    assert not problems
    assert d["phone"] == "+91 98765 43210" and d["registration"] == "KA01AB1234" and d["odometer_km"] == "12,000"
    assert d["prepared_for"] == report.REPORT_FOR[0]
    _, problems = report.validate_details(_details(name="", phone="12345", email="x@", registration="??",
                                                   incident_date="2999-01-01", odometer_km="-4"))
    joined = " ".join(problems)
    for word in ("Customer name", "Mobile", "Email", "Registration", "Date of incident", "Odometer"):
        assert word in joined
    d, problems = report.validate_details(_details(registration="22 BH 1234 AA"))
    assert not problems and d["registration"] == "22BH1234AA"


def test_inr_format():
    assert report.inr(1234567) == "INR 12,34,567" and report.inr(999) == "INR 999"


def test_word_and_pdf_reports():
    import docx

    d, _ = report.validate_details(_details())
    items = [{"item": 1, "photo": 1, "view": "front-left", "part": "front_door", "side": "left", "damage": "dent",
              "severity": "minor", "operation": "repair", "min_inr": 1000, "max_inr": 2000,
              "price_basis": "segment estimate, Mid-size SUV estimate"},
             {"item": 2, "photo": 1, "view": "front-left", "part": "roof", "side": "", "damage": "dent",
              "severity": "minor", "operation": "replace", "min_inr": 0, "max_inr": 0,
              "price_basis": "unpriced: no catalogue price"}]
    rep = report.build(d, {"make": "Hyundai", "model": "Creta", "year": 2023},
                       [{"photo": 1, "view": "front-left", "quality": "OK", "damages": 2}],
                       items, (1000, 2000), {"damage_model": True, "parts_model": True})
    assert re.match(r"^AC-\d{8}-[0-9A-F]{6}$", rep["report_id"])
    assert rep["estimate"]["unpriced"] == [2]
    overlay = np.zeros((60, 80, 3), np.uint8)
    b = report.to_docx(rep, [overlay])
    assert b[:2] == b"PK"
    doc = docx.Document(io.BytesIO(b))
    cells = " ".join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    assert "Asha <b>Rao</b>" in cells  # stored as text, never markup
    assert "front door (left)" in cells and "Hyundai Creta" in cells and "INR 1,000 to INR 2,000" in cells
    assert len(doc.inline_shapes) == 1
    paras = " ".join(p.text for p in doc.paragraphs)
    assert DISCLAIMER in paras and "item(s) 2" in paras
    pdf = report.to_pdf(rep, [overlay])
    assert pdf[:5] == b"%PDF-" and len(pdf) > 3000


def test_report_has_no_json_or_html_builders():
    assert not hasattr(report, "to_json") and not hasattr(report, "to_html")


# ---------- guard ----------
def test_rate_limiter():
    rl = RateLimiter(2, 60)
    rl.check("a")
    rl.check("a")
    with pytest.raises(RateLimitExceeded):
        rl.check("a")
    rl.check("b")


def test_client_ip():
    assert client_ip({"x-forwarded-for": "6.6.6.6, 1.2.3.4"}) == "1.2.3.4"  # spoofed first hop ignored
    assert client_ip({}, "9.9.9.9") == "9.9.9.9"


# ---------- vehicles and segment pricing ----------
def test_vehicle_list_and_segments():
    vs = pricing.vehicles()
    assert len(vs) >= 40 and len(pricing.MAKES) >= 7
    segs = pricing.segments()
    for v in vs.values():
        assert v.segment in segs, v
        assert v.price_source in {"catalogue", "segment"}
        if v.price_source == "catalogue":
            assert v.model in pricing.CATALOGUE_MODELS
    for s_ in segs.values():
        assert s_["anchors"] and all(a in pricing.CATALOGUE_MODELS for a in s_["anchors"])
    assert set(pricing.models_of("Tata")) >= {"Nexon", "Punch", "Harrier"}


def test_segment_quote_spans_anchors_widened():
    nexon = pricing.quote("Nexon", "front_bumper", "replace")
    xuv = pricing.quote("XUV700", "front_bumper", "replace")
    creta = pricing.quote("Creta", "front_bumper", "replace", {k: v for k, v in pricing.load_catalogue().items() if k[0] != "Creta"})
    assert creta.basis == "segment estimate" and creta.priced
    assert creta.min_inr == round(min(nexon.min_inr, xuv.min_inr) * 0.9)
    assert creta.max_inr == round(max(nexon.max_inr, xuv.max_inr) * 1.1)
    swift = pricing.quote("Swift", "front_bumper", "replace")
    assert swift.basis in {"sourced", "assumption"}


def test_parse_price_list():
    pl, problems = pricing.parse_price_list("part,operation,min_inr,max_inr\nheadlamp,replace,\"1,000\",1200\n",
                                            {"headlamp"})
    assert pl == {("headlamp", "replace"): (1000, 1200, "")} and not problems
    pl, problems = pricing.parse_price_list("a,b\n1,2\n", {"headlamp"})
    assert not pl and "columns" in problems[0]


def test_report_survives_xml_invalid_text_and_keeps_photo_numbers():
    import docx

    d, _ = report.validate_details(_details())
    d["name"] = "Bad\uffffName\ud800"
    items = [{"item": "1\x07", "photo": 2, "view": "front", "part": "fender", "side": "left", "damage": "dent",
              "severity": "minor", "operation": "repair", "min_inr": 1, "max_inr": 2,
              "price_basis": "your price list, note\x07here"}]
    photos = [{"photo": 1, "view": "close-up", "quality": "too blurry", "damages": 0},
              {"photo": 2, "view": "front", "quality": "OK", "damages": 1}]
    rep = report.build(d, {"make": "Hyundai", "model": "Creta", "year": 2023}, photos, items, (1, 2), {})
    overlays = [None, np.zeros((60, 80, 3), np.uint8)]  # photo 1 rejected
    doc = docx.Document(io.BytesIO(report.to_docx(rep, overlays)))
    cells = " ".join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    assert "BadName" in cells and "notehere" in cells
    assert "Photo 2 (front)" in cells and "Photo 1" not in cells.replace("Photo 1:", "")
    assert report.to_pdf(rep, overlays)[:5] == b"%PDF-"
