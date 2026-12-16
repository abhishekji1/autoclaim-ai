"""Offline unit tests for the core (no model weights needed)."""
from __future__ import annotations

import csv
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
    for m in pricing.MODELS:  # every model must price the common items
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
def test_report_html_escapes_and_has_disclaimer():
    items = [{"item": 1, "photo": 1, "view": "front", "part": "<script>alert(1)</script>", "damage": "dent",
              "severity": "minor", "operation": "repair", "min_inr": 1000, "max_inr": 2000, "price_basis": "assumption"}]
    rep = report.build({"model": "Swift", "year": 2022}, [{"photo": 1, "view": "front", "quality": "OK"}],
                       items, (1000, 2000), {"damage_model": True})
    h = report.to_html(rep, [np.zeros((50, 50, 3), np.uint8)])
    assert "<script>alert" not in h and "&lt;script&gt;" in h
    assert DISCLAIMER in h and "data:image/jpeg;base64," in h
    j = report.to_json(rep)
    assert '"disclaimer"' in j and rep["estimate_inr"]["min"] == 1000 and rep["estimate_inr"]["unpriced_items"] == []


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
