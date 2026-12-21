"""Pipeline + UI-handler tests with the detectors mocked (offline, no weights)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app import damage, parts, pipeline
from app.models import Instance

FIX = Path(__file__).parent / "fixtures"


def _mask(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


@pytest.fixture()
def fake_models(monkeypatch):
    def fake_damage(rgb, conf=0.25):
        h, w = rgb.shape[:2]
        return [Instance("dent", 0.8, _mask(h, w, h // 2, h // 2 + 40, w // 2, w // 2 + 40), (w // 2, h // 2, w // 2 + 40, h // 2 + 40)),
                Instance("broken_lamp", 0.7, _mask(h, w, 10, 30, 10, 30), (10, 10, 30, 30))]

    def fake_parts(rgb, conf=0.3):
        h, w = rgb.shape[:2]
        return [Instance("Front-bumper", 0.9, _mask(h, w, h // 2 - 50, h, 0, w), (0, h // 2 - 50, w, h)),
                Instance("Grille", 0.9, _mask(h, w, h // 2 - 90, h // 2 - 50, w // 3, 2 * w // 3),
                         (w // 3, h // 2 - 90, 2 * w // 3, h // 2 - 50)),
                Instance("Hood", 0.9, _mask(h, w, h // 4, h // 2 - 90, w // 4, 3 * w // 4),
                         (w // 4, h // 4, 3 * w // 4, h // 2 - 90))]

    monkeypatch.setattr(damage, "detect", fake_damage)
    monkeypatch.setattr(damage, "available", lambda: True)
    monkeypatch.setattr(parts, "detect", fake_parts)
    monkeypatch.setattr(parts, "available", lambda: True)


def load(name):
    return np.array(Image.open(FIX / name).convert("RGB"))


def test_pipeline_end_to_end_mocked(fake_models):
    blurry = np.full((600, 800, 3), 128, np.uint8)
    res = pipeline.analyze([load("hitl_cc0_101.jpg"), blurry], "Swift")
    assert res.photos[0].view == "front"  # inferred from the (fake) bumper, grille and bonnet
    assert res.photos[0].quality.ok and not res.photos[1].quality.ok
    assert len(res.items) == 2  # only the accepted photo produces items
    dent, lamp = res.items
    assert dent["part"] == "front_bumper" and dent["operation"] in {"repair", "paint", "replace"}
    assert lamp["part"] == "headlamp"  # no part overlap -> fallback from the detected front view
    assert lamp["side"] == "right"  # image left of the front face = the car's right
    assert lamp["operation"] == "replace"
    for it in res.items:
        assert "min_inr" in it and "price_basis" in it
        assert not pipeline.validate_item(it)
    assert res.photos[0].overlay is not None and res.photos[0].overlay.shape == res.photos[0].overlay.shape


def test_validate_item_flags_bad_values():
    errs = pipeline.validate_item({"item": 1, "part": "spoiler", "damage": "dent", "severity": "huge", "operation": "repair"})
    assert len(errs) == 2


def test_ui_handlers_strip_exif_and_delete_upload(tmp_path, fake_models):
    import gradio_app as ga

    # an upload with EXIF (orientation + a GPS-ish tag) must be decoded and then deleted
    src = tmp_path / "upload.jpg"
    im = Image.open(FIX / "hitl_cc0_105.jpg")
    exif = im.getexif()
    exif[0x0112] = 1
    exif[0x010F] = "SecretCam"
    im.save(src, exif=exif)
    rgb = ga.load_and_forget(str(src))
    assert not src.exists() and rgb.ndim == 3

    src2 = tmp_path / "u2.jpg"
    Image.open(FIX / "hitl_cc0_101.jpg").save(src2)
    imgs = [str(src2)] + [None] * 5
    out = ga.run_analysis("Maruti Suzuki", "Swift", 2021, None, *imgs, request=None)
    md, gallery, df, total, state, _item_upd, *cleared = out
    assert not src2.exists() and all(c is None for c in cleared)
    assert len(df) == 2 and "Indicative estimate" in total and "detected view: **front**" in md
    # edit item 2 -> part tail_lamp, left; recompute keeps 2 rows
    df2, total2, _ = ga.apply_edit("2", "tail_lamp", "left", "broken_lamp", "moderate", "replace", df,
                                   "Maruti Suzuki", "Swift", None)
    assert df2.loc[df2["item"] == 2, "part"].item() == "tail_lamp"
    assert df2.loc[df2["item"] == 2, "side"].item() == "left"
    details = {k: "" for k in ga.DETAIL_KEYS}
    details.update(prepared_for="Dealer / workshop", name="Test Customer", phone="+91 98765 43210",
                   email="t@example.com", registration="mh 12 ab 1234")
    docx_p, pdf_p, msg = ga.make_reports(df2, "Maruti Suzuki", "Swift", None, state,
                                         *[details[k] for k in ga.DETAIL_KEYS])
    assert docx_p.endswith(".docx") and pdf_p.endswith(".pdf") and "ready" in msg
    assert Path(pdf_p).read_bytes()[:5] == b"%PDF-"
    import docx
    text = "\n".join(c.text for t in docx.Document(docx_p).tables for row in t.rows for c in row.cells)
    assert "Test Customer" in text and "MH12AB1234" in text and "tail lamp (left)" in text
    assert not list(Path(docx_p).parent.glob("*.json")) and not list(Path(docx_p).parent.glob("*.html"))


def test_ui_requires_make_model_and_details(tmp_path, fake_models):
    import gradio as gr

    import gradio_app as ga

    src = tmp_path / "u.jpg"
    Image.open(FIX / "hitl_cc0_101.jpg").save(src)
    with pytest.raises(gr.Error):  # model that does not belong to the make
        ga.run_analysis("Tata", "Swift", 2021, None, str(src), *[None] * 5, request=None)
    assert not src.exists()
    src = tmp_path / "u2.jpg"
    Image.open(FIX / "hitl_cc0_101.jpg").save(src)
    out = ga.run_analysis("Hyundai", "Creta", 2023, None, str(src), *[None] * 5, request=None)
    df, state = out[2], out[4]
    assert "segment estimate" in " ".join(df["price_basis"])
    with pytest.raises(gr.Error):  # no customer name / phone
        ga.make_reports(df, "Hyundai", "Creta", None, state, *[""] * len(ga.DETAIL_KEYS))


def test_incompatible_part_falls_back_to_view():
    assert not pipeline.compatible("flat_tyre", "rear_door")
    assert not pipeline.compatible("broken_lamp", "rocker_panel")
    assert pipeline.compatible("dent", "front_door") and not pipeline.compatible("scratch", "tyre")
    assert pipeline.fallback_part("broken_lamp", "rear") == "tail_lamp"
    assert pipeline.fallback_part("flat_tyre", "left") == "tyre"
    assert pipeline.fallback_part("dent", "left") == "unknown"
    assert pipeline.fallback_part("glass_shatter", "front-left") == "windshield"
    assert pipeline.fallback_part("glass_shatter", "right") == "door_glass"
    assert pipeline.fallback_part("broken_lamp", "close-up") == "unknown"


def test_uploads_deleted_on_every_error_path(tmp_path, fake_models, monkeypatch):
    import gradio as gr

    import gradio_app as ga

    def fresh():
        a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
        Image.open(FIX / "hitl_cc0_101.jpg").save(a)
        b.write_bytes(b"not an image")
        return [str(a), str(b)] + [None] * 4

    cases = [(None, None, 2021), ("Maruti Suzuki", "Swift", None), ("Maruti Suzuki", "Swift", float("inf")),
             ("Maruti Suzuki", "Swift", 2021)]  # last one: photo 2 is not an image
    for make, model, year in cases:
        imgs = fresh()
        with pytest.raises(gr.Error):
            ga.run_analysis(make, model, year, None, *imgs, request=None)
        assert not any(Path(p).exists() for p in imgs if p), (model, year)


def test_duplicate_and_garbage_item_numbers():
    import gradio_app as ga

    df = ga.items_df([{"item": 1, "part": "bonnet", "damage": "dent", "severity": "minor", "operation": "repair"},
                      {"item": 1, "part": "bonnet", "damage": "dent", "severity": "minor", "operation": "repair"}])
    _, md = ga.recompute(df, "Maruti Suzuki", "Swift", None)
    assert "duplicate item number" in md
    df2 = ga.items_df([{"item": "abc", "part": "bonnet", "damage": "dent", "severity": "minor", "operation": "repair"}])
    out, _, _ = ga.add_item("bonnet", "", "dent", "minor", "repair", df2, "Maruti Suzuki", "Swift", None)
    assert len(out) == 2


def test_resolution_checked_before_downscale(fake_models):
    wide = np.random.default_rng(0).integers(0, 255, (400, 5000, 3), dtype=np.uint8)
    res = pipeline.analyze([wide], "Swift")
    assert not any("resolution" in r for r in res.photos[0].quality.reasons)


def test_same_damage_on_same_part_is_one_item(monkeypatch):
    """Regression (live run): two cracks on one bumper were priced as two bumper repairs."""
    def two_cracks(rgb, conf=0.25):
        h, w = rgb.shape[:2]
        return [Instance("crack", 0.6, _mask(h, w, 300, 320, 100, 140), (100, 300, 140, 320)),
                Instance("crack", 0.5, _mask(h, w, 330, 350, 200, 240), (200, 330, 240, 350)),
                Instance("dent", 0.5, _mask(h, w, 10, 20, 10, 20), (10, 10, 20, 20))]

    def bumper(rgb, conf=0.3):
        h, w = rgb.shape[:2]
        return [Instance("Front-bumper", 0.9, _mask(h, w, 250, h, 0, w), (0, 250, w, h))]

    monkeypatch.setattr(damage, "detect", two_cracks)
    monkeypatch.setattr(damage, "available", lambda: True)
    monkeypatch.setattr(parts, "detect", bumper)
    monkeypatch.setattr(parts, "available", lambda: True)
    res = pipeline.analyze([load("hitl_cc0_101.jpg")], "Swift")
    cracks = [i for i in res.items if i["damage"] == "crack"]
    assert len(cracks) == 1 and cracks[0]["instances"] == 2 and cracks[0]["confidence"] == 0.6
    assert [i["part"] for i in res.items if i["damage"] == "dent"] == ["unknown"]


def test_price_list_upload_overrides_and_is_deleted(tmp_path, fake_models):
    import gradio_app as ga

    f = tmp_path / "pl.csv"
    f.write_text("part,operation,min_inr,max_inr,notes\nheadlamp,replace,1000,1100,dealer rate\n"
                 "spoiler,replace,1,2,\nbonnet,paint,9,1,\n", encoding="utf-8")
    pl, msg = ga.load_price_list(str(f))
    assert not f.exists()
    assert pl == {("headlamp", "replace"): (1000, 1100, "dealer rate")}
    assert "unknown part" in msg and "min_inr <= max_inr" in msg
    items = [{"item": 1, "part": "headlamp", "side": "left", "damage": "broken_lamp", "severity": "moderate",
              "operation": "replace"}]
    md = ga.total_md(items, "Swift", pl)
    assert items[0]["price_basis"].startswith("your price list") and items[0]["min_inr"] == 1000
    assert "your price list" in md


def test_purge_old_reports_removes_only_old_report_dirs(tmp_path):
    import os
    import time

    import gradio_app as ga

    old, new, other = tmp_path / "r_old", tmp_path / "r_new", tmp_path / "unrelated_old"
    for d in (old, new, other):
        d.mkdir()
        (d / "AC-1_Name.pdf").write_bytes(b"x")
    past = time.time() - 3600
    os.utime(old, (past, past))
    os.utime(other, (past, past))
    assert ga.purge_old_reports(900, root=str(tmp_path)) == 1
    assert not old.exists() and new.exists() and other.exists()


def test_bind_views_ignores_typed_views():
    import gradio_app as ga

    photos = [{"photo": 1, "view": "front"}, {"photo": 2, "view": "front-right"}]
    items = [{"item": 1, "photo": 2, "view": "rear"}, {"item": 2, "photo": "manual", "view": "rear"},
             {"item": 3, "photo": 9, "view": "left"}]
    out = ga.bind_views(items, photos)
    assert [(i["photo"], i["view"]) for i in out] == [(2, "front-right"), ("manual", ""), ("manual", "")]


def test_side_cleared_on_parts_without_sides():
    import gradio_app as ga

    df = pd.DataFrame([{**{c: "" for c in pipeline.ITEM_COLUMNS}, "item": 1, "part": "bonnet", "side": "left"},
                       {**{c: "" for c in pipeline.ITEM_COLUMNS}, "item": 2, "part": "front_door", "side": "left"}])
    assert [i["side"] for i in ga.df_items(df)] == ["", "left"]


def test_sparse_photo_numbers(fake_models):
    result = pipeline.analyze([None, None, load("hitl_cc0_101.jpg")], "Swift")
    assert [p.index for p in result.photos] == [3]
    assert result.items and all(i["photo"] == 3 for i in result.items)
