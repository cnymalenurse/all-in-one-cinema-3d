# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""✓ Automatic colour correction after the colour AI - makes colorized video look like real colour film.

Measured on every frame (on a small copy, so it costs almost nothing), smoothed over time and reset at
scene cuts so it never 'pumps':
  1. Colour cast   - in real photos the near-grey parts (walls, roads, white shirts, sky haze) are about
                     neutral. The AI often tints the whole frame (green, yellow, sepia); that common tint
                     is measured on the near-grey pixels and taken out.
  2. Colour strength - natural photos have a typical colourfulness. A washed-out result is lifted, an
                     over-coloured one calmed, within safe limits (0.85x - 1.3x).
  3. Shadows & highlights - real film is almost grey in deep shadows and bright highlights; colour there
                     is limited the same way (no coloured blacks, no tinted whites).
  4. Skin          - skin-coloured areas keep their colour while the rest is corrected (no grey faces).
The colour style you chose (Warm Vintage, Technicolor ...) is applied after this, so its look stays."""
import numpy as np

TARGET_C = 17.0       # typical median colourfulness (CIELab chroma) of coloured areas in real colour film
NEUTRAL_C = 12.0      # chroma below this counts as 'near grey'


def chroma_limit(L):
    return 6.0 + 64.0 * np.sin(np.pi * np.clip(L, 0, 100) / 100.0) ** 0.9


def measure(L, a, b, target=TARGET_C, wb=1.0, sat=1.0):
    """Small (h,w) arrays -> (cast_a, cast_b, gain) for one frame."""
    C = np.hypot(a, b)
    mid = (L > 15) & (L < 92)
    hue = np.degrees(np.arctan2(b, a)) % 360
    skin = (np.abs(hue - 52) < 30) & (C > 13) & (C < 50)
    neutral = mid & (C < NEUTRAL_C) & ~skin
    if neutral.mean() > 0.03:
        ca, cb = float(np.median(a[neutral])), float(np.median(b[neutral]))
    else:                                       # hardly any grey areas: only a gentle global estimate
        ca, cb = float(np.median(a[mid])) * 0.3 if mid.any() else 0.0, float(np.median(b[mid])) * 0.3 if mid.any() else 0.0
    ca, cb = float(np.clip(ca, -8, 8)) * wb, float(np.clip(cb, -8, 8)) * wb
    coloured = mid & (C > 4)
    if coloured.mean() > 0.05:
        med = float(np.median(np.hypot(a[coloured] - ca, b[coloured] - cb)))
        gain = float(np.clip((target / max(med, 1.0)) ** 0.5, 0.85, 1.3))   # move half-way to natural
    else:
        gain = 1.0
    return ca, cb, float(np.clip(gain * sat, 0.7, 1.6))


def scale(cast_a, cast_b, gain, intensity):
    """🎚 Correction intensity: 0 = no correction, 1 = the preset as designed, 2 = twice as strong.
    Above 100% the colours also get a little stronger (+30% at 200%)."""
    k = float(np.clip(intensity, 0.0, 2.0))
    g = (1.0 + (gain - 1.0) * k) * (1.0 + 0.3 * max(0.0, k - 1.0))
    return cast_a * k, cast_b * k, float(np.clip(g, 0.4, 2.0))


class AutoColor:
    def __init__(self, params=None, smooth=0.9):
        """params from colorfix.autocolor_params(preset, intensity): target, sat, warm, wb, intensity."""
        p = params or {}
        self.target, self.sat = p.get("target", TARGET_C), p.get("sat", 1.0)
        self.intensity = float(p.get("intensity", 1.0))
        self.wb, self.warm = p.get("wb", 1.0), p.get("warm", 0.0) * self.intensity
        self.k, self.state = smooth, None

    def reset(self):
        self.state = None

    def update(self, L, a, b, cut=False):
        m = np.array(measure(L, a, b, self.target, self.wb, self.sat), np.float64)
        if self.state is None or cut:
            self.state = m
        else:
            self.state = self.k * self.state + (1 - self.k) * m
        return scale(*(float(v) for v in self.state), self.intensity)


def correct_np(L, a, b, cast_a, cast_b, gain):
    """Apply the correction (numpy; the colorizer uses the same formula on the GPU)."""
    C = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360
    skin = np.clip(1 - np.abs(hue - 52) / 30, 0, 1) * np.clip((C - 11) / 6, 0, 1)
    a2, b2 = (a - cast_a) * gain, (b - cast_b) * gain
    keep = 0.5 * skin                         # skin moves only half as much
    a2, b2 = a2 * (1 - keep) + a * keep, b2 * (1 - keep) + b * keep
    lim = chroma_limit(L)
    s = np.minimum(1.0, lim / (np.hypot(a2, b2) + 1e-3))
    return a2 * s, b2 * s


def correct_torch(L, ab, cast_a, cast_b, gain, warm=0.0):
    """L (B,1,H,W), ab (B,2,H,W) torch -> corrected ab."""
    import math

    import torch
    a, b = ab[:, :1], ab[:, 1:2]
    C = torch.sqrt(a * a + b * b)
    hue = torch.rad2deg(torch.atan2(b, a)) % 360
    skin = (1 - (hue - 52).abs() / 30).clamp(0, 1) * ((C - 11) / 6).clamp(0, 1)
    a2, b2 = (a - cast_a) * gain, (b - cast_b) * gain
    keep = 0.5 * skin
    a2, b2 = a2 * (1 - keep) + a * keep + 2.0 * warm, b2 * (1 - keep) + b * keep + 6.0 * warm
    lim = 6.0 + 64.0 * torch.sin(math.pi * L.clamp(0, 100) / 100.0).clamp(min=0) ** 0.9
    s = (lim / (torch.sqrt(a2 * a2 + b2 * b2) + 1e-3)).clamp(max=1.0)
    return torch.cat([a2 * s, b2 * s], 1)


# ------------------------------------------------------------------ ⭐ suggest the best-looking correction
def naturalness(rgb_u8):
    """How natural a colorized frame looks (lower = better) -> (score, details).
    Real colour film: near-grey things (walls, roads, white shirts, sky haze) are about neutral, the coloured parts
    have a typical colour strength, there is a full range from dark to bright, and nothing is clipped."""
    from .colorspace import rgb_to_lab
    im = np.asarray(rgb_u8)
    step = max(1, int(np.ceil(max(im.shape[:2]) / 240)))
    small = im[::step, ::step].astype(np.float32) / 255.0
    lab = rgb_to_lab(np.ascontiguousarray(small.transpose(2, 0, 1))[None])[0]
    L, a, b = lab[0], lab[1], lab[2]
    C = np.hypot(a, b)
    mid = (L > 15) & (L < 92)
    hue = np.degrees(np.arctan2(b, a)) % 360
    skin = (np.abs(hue - 52) < 30) & (C > 13) & (C < 50)
    neutral = mid & (C < 7.0) & ~skin           # only truly grey things (a pale blue sky is allowed to be blue)
    if neutral.mean() > 0.03:
        cast = float(np.hypot(np.median(a[neutral]), np.median(b[neutral])))
    else:
        cast = 0.3 * float(np.hypot(np.median(a[mid]), np.median(b[mid]))) if mid.any() else 0.0
    coloured = mid & (C > 4)
    chroma = float(np.median(C[coloured])) if coloured.mean() > 0.05 else 0.0
    colour_off = abs(np.log(max(chroma, 2.0) / TARGET_C))          # too washed-out or too loud
    lo, hi = np.percentile(L, 2), np.percentile(L, 98)
    flat = max(0.0, 75.0 - float(hi - lo)) / 75.0                    # weak contrast
    clip = float(((small < 0.01) | (small > 0.99)).any(2).mean())    # burnt-out or crushed areas
    skin_off = 0.0
    if skin.mean() > 0.01:                                           # skin should be warm, not grey or orange
        skin_off = abs(float(np.median(C[skin])) - 24.0) / 24.0
    score = cast / 4.0 + colour_off * 2.0 + flat * 1.5 + clip * 6.0 + skin_off * 0.8
    return float(score), dict(cast=cast, chroma=chroma, contrast=float(hi - lo), clipped=clip)


def suggest(images):
    """images: [rgb uint8] (the corrected examples) -> (index of the most natural one, plain-English reason)."""
    scored = [(naturalness(im), i) for i, im in enumerate(images)]
    (best, d), i = min(scored, key=lambda x: x[0][0])
    why = []
    if d["cast"] < 3:
        why.append("neutral whites and greys")
    why.append("natural colour strength" if abs(np.log(max(d["chroma"], 2) / TARGET_C)) < 0.25 else
               ("the fullest colour" if d["chroma"] < TARGET_C else "lively colour"))
    if d["contrast"] > 70:
        why.append("good contrast")
    if d["clipped"] < 0.01:
        why.append("nothing burnt out")
    return i, ", ".join(why)
