# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🟢 Green haze removal - colour models that are unsure often fill skin, clothing and walls with a faint, murky
green. Real greens (grass, trees, a green dress) are strong, clear colours; the haze is a WEAK green tint.

The rule (Lab colour, the same in the colorizer and in the step 9 colour check):
  • the colour's hue is in the green range (yellow-green ... green-cyan) AND it is weak (low colour strength);
  • such pixels lose their green: the green-red axis goes to neutral with a slight warm touch and the yellow is
    reduced a little - skin becomes natural skin, clothing / walls their neutral or warm colour;
  • strong greens are untouched; with the segmentation model, anything recognised as plants / grass is protected.
Brightness (the detail of the picture) is never changed."""
import numpy as np

HUE_LO, HUE_HI = 100.0, 170.0     # degrees in the a/b plane: yellow-green ... green-cyan
SOFT = 15.0                       # soft edges of the hue range
C_FULL, C_NONE = 10.0, 24.0       # weak colour (≤ C_FULL) is fully corrected, strong (≥ C_NONE) not at all
STRENGTH = 0.85
HAZE_SHARE = 0.08                 # share of the frame with green haze that counts as a defect (step 9)


def _zone(h):
    lo = np.clip((h - (HUE_LO - SOFT)) / SOFT, 0, 1)
    hi = np.clip(((HUE_HI + SOFT) - h) / SOFT, 0, 1)
    return np.minimum(lo, hi)


def weight(a, b):
    """0..1 how much a pixel is 'green haze' (numpy arrays of Lab a, b)."""
    h = np.degrees(np.arctan2(b, a)) % 360.0
    c = np.hypot(a, b)
    return _zone(h) * np.clip((C_NONE - c) / (C_NONE - C_FULL), 0, 1) * (c > 1.5)


def fix(a, b, protect=None, strength=STRENGTH):
    """-> corrected (a, b). protect: bool mask of plants / grass (kept as they are)."""
    w = np.clip(weight(a, b) * float(strength) / 0.6, 0, 1)     # clear haze is removed completely
    if protect is not None:
        w = np.where(protect, 0.0, w)
    a2 = a + w * (np.maximum(0.0, -a) + 2.0)          # green -> neutral, with a slight warm touch
    b2 = b * (1.0 - 0.35 * w)
    return a2.astype(np.float32), b2.astype(np.float32)


def share(a, b, L=None):
    """Share of the picture covered by green haze (for the colour check)."""
    w = weight(a, b)
    if L is not None:                                  # very dark / very bright pixels hardly show colour (L 0-255)
        w = w * ((L > 25) & (L < 245))
    return float((w > 0.5).mean())


def fix_torch(ab, protect=None, strength=STRENGTH):
    """Torch version for the colorizer: ab (B,2,H,W) Lab -> corrected ab (same shape / device)."""
    import torch
    a, b = ab[:, 0:1], ab[:, 1:2]
    h = torch.rad2deg(torch.atan2(b, a)) % 360.0
    c = torch.sqrt(a * a + b * b)
    zone = torch.minimum(((h - (HUE_LO - SOFT)) / SOFT).clamp(0, 1), (((HUE_HI + SOFT) - h) / SOFT).clamp(0, 1))
    w = (zone * ((C_NONE - c) / (C_NONE - C_FULL)).clamp(0, 1) * (c > 1.5).float() * float(strength) / 0.6).clamp(0, 1)
    if protect is not None:
        w = w * (~protect).float()
    a2 = a + w * ((-a).clamp_min(0.0) + 2.0)
    b2 = b * (1.0 - 0.35 * w)
    return torch.cat([a2, b2], 1)

