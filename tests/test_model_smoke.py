"""Model smoke test on 2 sample images (CC0 Humans in the Loop photos).

Needs the trained weights: ./weights/*.pt or the private HF model repo via HF_TOKEN.
Skips locally when weights are unavailable; CI sets AUTOCLAIM_REQUIRE_MODEL=1 so a skip becomes a failure.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import damage, parts, pipeline

FIX = Path(__file__).parent / "fixtures"
REQUIRE = os.getenv("AUTOCLAIM_REQUIRE_MODEL") == "1"


@pytest.fixture(scope="module")
def models_ready():
    ok = damage.available() and parts.available()
    if not ok:
        if REQUIRE:
            pytest.fail("model weights unavailable but AUTOCLAIM_REQUIRE_MODEL=1")
        pytest.skip("model weights unavailable")


@pytest.mark.parametrize("name,view", [("hitl_cc0_101.jpg", "front-right"), ("hitl_cc0_105.jpg", "front-right")])
def test_models_run_on_samples(models_ready, name, view):
    rgb = np.array(Image.open(FIX / name).convert("RGB"))
    dets = damage.detect(rgb)
    prts = parts.detect(rgb)
    assert all(d.label in damage.DAMAGE_CLASSES for d in dets)
    assert all(p.label in parts.CLASS_TO_PART for p in prts)
    assert prts, "parts model found no car parts in a full-car photo"
    res = pipeline.analyze([rgb], "Swift")
    assert res.photos[0].quality.ok
    assert res.photos[0].view == view, res.photos[0].view_reason
    for it in res.items:
        assert not pipeline.validate_item(it), it


def test_front_crash_sample_has_damage(models_ready):
    rgb = np.array(Image.open(FIX / "hitl_cc0_101.jpg").convert("RGB"))
    assert damage.detect(rgb, conf=0.15), "no damage found on an obviously crashed front end"
