"""Pipeline + UI-handler tests with the detectors mocked (offline, no weights)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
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
        return [Instance("Front-bumper", 0.9, _mask(h, w, h // 2 - 50, h, 0, w), (0, h // 2 - 50, w, h))]

    monkeypatch.setattr(damage, "detect", fake_damage)
    monkeypatch.setattr(damage, "available", lambda: True)
    monkeypatch.setattr(parts, "detect", fake_parts)
    monkeypatch.setattr(parts, "available", lambda: True)


def load(name):
    return np.array(Image.open(FIX / name).convert("RGB"))


def test_pipeline_end_to_end_mocked(fake_models):
    blurry = np.full((600, 800, 3), 128, np.uint8)
    res = pipeline.analyze([(load("hitl_cc0_101.jpg"), "front"), (blurry, "rear")], "Swift")
    assert res.photos[0].quality.ok and not res.photos[1].quality.ok
    assert len(res.items) == 2  # only the accepted photo produces items
    dent, lamp = res.items
    assert dent["part"] == "front_bumper" and dent["operation"] in {"repair", "paint", "replace"}
    assert lamp["part"] == "headlamp"  # no part overlap -> front-view fallback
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
    views = ["front"] + [None] * 5
    out = ga.run_analysis("Swift", 2021, *imgs, *views, request=None)
    md, gallery, df, total, state, _item_upd, *cleared = out
    assert not src2.exists() and all(c is None for c in cleared)
    assert len(df) == 2 and "Indicative estimate" in total
    # edit item 2 -> part tail_lamp; recompute keeps 2 rows
    df2, total2, _ = ga.apply_edit("2", "tail_lamp", "broken_lamp", "moderate", "replace", df, "Swift")
    assert df2.loc[df2["item"] == 2, "part"].item() == "tail_lamp"
    j, h = ga.make_reports(df2, "Swift", state)
    assert Path(j).read_text(encoding="utf-8").count('"item"') == 2
    assert "Indicative estimate" in Path(h).read_text(encoding="utf-8")


def test_ui_requires_view(tmp_path, fake_models):
    import gradio as gr

    import gradio_app as ga

    src = tmp_path / "u.jpg"
    Image.open(FIX / "hitl_cc0_101.jpg").save(src)
    with pytest.raises(gr.Error):
        ga.run_analysis("Swift", 2021, str(src), *[None] * 5, *[None] * 6, request=None)
    assert not src.exists()


def test_incompatible_part_falls_back_to_view():
    assert not pipeline.compatible("flat_tyre", "rear_door")
    assert not pipeline.compatible("broken_lamp", "rocker_panel")
    assert pipeline.compatible("dent", "front_door") and not pipeline.compatible("scratch", "tyre")
    assert pipeline.fallback_part("broken_lamp", "rear") == "tail_lamp"
    assert pipeline.fallback_part("flat_tyre", "left") == "tyre"
    assert pipeline.fallback_part("dent", "left") == "unknown"


def test_uploads_deleted_on_every_error_path(tmp_path, fake_models, monkeypatch):
    import gradio as gr

    import gradio_app as ga

    def fresh():
        a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
        Image.open(FIX / "hitl_cc0_101.jpg").save(a)
        b.write_bytes(b"not an image")
        return [str(a), str(b)] + [None] * 4

    cases = [(None, 2021, ["front", "front"]), ("Swift", None, ["front", "front"]), ("Swift", float("inf"), ["front", "front"]),
             ("Swift", 2021, ["front", "front"])]  # last one: photo 2 is not an image
    for model, year, v in cases:
        imgs = fresh()
        with pytest.raises(gr.Error):
            ga.run_analysis(model, year, *imgs, *(v + [None] * 4), request=None)
        assert not any(Path(p).exists() for p in imgs if p), (model, year)


def test_duplicate_and_garbage_item_numbers():
    import gradio_app as ga

    df = ga.items_df([{"item": 1, "part": "bonnet", "damage": "dent", "severity": "minor", "operation": "repair"},
                      {"item": 1, "part": "bonnet", "damage": "dent", "severity": "minor", "operation": "repair"}])
    _, md = ga.recompute(df, "Swift")
    assert "duplicate item number" in md
    df2 = ga.items_df([{"item": "abc", "part": "bonnet", "damage": "dent", "severity": "minor", "operation": "repair"}])
    out, _, _ = ga.add_item("bonnet", "dent", "minor", "repair", df2, "Swift")
    assert len(out) == 2


def test_resolution_checked_before_downscale(fake_models):
    wide = np.random.default_rng(0).integers(0, 255, (400, 5000, 3), dtype=np.uint8)
    res = pipeline.analyze([(wide, "left")], "Swift")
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
    res = pipeline.analyze([(load("hitl_cc0_101.jpg"), "front")], "Swift")
    cracks = [i for i in res.items if i["damage"] == "crack"]
    assert len(cracks) == 1 and cracks[0]["instances"] == 2 and cracks[0]["confidence"] == 0.6
    assert [i["part"] for i in res.items if i["damage"] == "dent"] == ["unknown"]
