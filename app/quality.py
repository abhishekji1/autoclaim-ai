"""Photo quality gate: blur (variance of the Laplacian) and exposure checks with OpenCV.

Images are analysed at a fixed working size so the blur threshold does not depend on camera resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

WORK_LONG_SIDE = 1000
MIN_SHORT_SIDE = 320
BLUR_MIN_VAR = 60.0  # Laplacian variance below this = too blurry
DARK_MEAN = 45.0  # mean grey level (0-255) below this = too dark
BRIGHT_MEAN = 215.0  # above this = washed out
CLIP_FRAC = 0.40  # share of pixels at the extremes (<=5 or >=250) above this = badly exposed


@dataclass
class QualityResult:
    ok: bool
    blur_var: float
    brightness: float
    dark_clip: float
    bright_clip: float
    reasons: list[str] = field(default_factory=list)

    def message(self) -> str:
        if self.ok:
            return "OK"
        return "Rejected: " + "; ".join(self.reasons)


def _work_gray(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h, w = gray.shape[:2]
    scale = WORK_LONG_SIDE / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return gray


def check_quality(rgb: np.ndarray) -> QualityResult:
    """Check an RGB uint8 image. Returns ok=False with human-readable reasons when it should be retaken."""
    if rgb is None or rgb.size == 0:
        return QualityResult(False, 0.0, 0.0, 0.0, 0.0, ["empty image"])
    h, w = rgb.shape[:2]
    reasons: list[str] = []
    if min(h, w) < MIN_SHORT_SIDE:
        reasons.append(f"resolution too low ({w}x{h}); use at least {MIN_SHORT_SIDE}px on the short side")
    gray = _work_gray(rgb)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    dark_clip = float((gray <= 5).mean())
    bright_clip = float((gray >= 250).mean())
    if blur_var < BLUR_MIN_VAR:
        reasons.append(f"photo is blurry (sharpness {blur_var:.0f}, need >= {BLUR_MIN_VAR:.0f}); hold the camera steady and refocus")
    if mean < DARK_MEAN or dark_clip > CLIP_FRAC:
        reasons.append(f"photo is too dark (brightness {mean:.0f}/255); add light or move out of shadow")
    elif mean > BRIGHT_MEAN or bright_clip > CLIP_FRAC:
        reasons.append(f"photo is overexposed (brightness {mean:.0f}/255); avoid direct sun or flash glare")
    return QualityResult(not reasons, blur_var, mean, dark_clip, bright_clip, reasons)
