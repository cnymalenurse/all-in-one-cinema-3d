# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""💡 Light-aware colour - night looks like night, candle-light glows warm, daylight stays clean.

Colour models colour every picture as if it were lit by plain daylight, so a night street comes out the same as a
sunny one, only darker, and a candle-lit room looks grey-brown. Here the brightness of each picture tells what kind
of light it has:
  🌙 night        - mostly dark, almost no bright areas  -> cool moonlight blue in the shadows, a little calmer colour
  🕯 lamp / candle - dark room with small bright spots    -> a warm glow spreading from the bright spots
  ☀ daylight     - bright, often a bright sky at the top -> warm sunlit highlights, slightly cool skylight shadows
The kind of light is followed smoothly through a scene (no flicker) and starts fresh after a scene cut. The change
is gentle - it nudges colours the way real light does; it never repaints them."""
import numpy as np

STRENGTH = 1.0          # 0 = off, 1 = normal
SMOOTH = 0.85           # how slowly the kind of light changes inside a scene (0 = at once, 0.95 = very slowly)


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def scores(L):
    """L (H,W) 0..100 -> dict(night, lamp, day) each 0..1 (how much the picture looks lit like that)."""
    L = np.asarray(L, np.float32)
    if L.size == 0:
        return dict(night=0.0, lamp=0.0, day=0.0)
    m = float(L.mean())
    dark = float((L < 20).mean())
    bright = float((L > 78).mean())
    h = L.shape[0]
    top = float(L[: max(1, h // 4)].mean())
    rest = float(L[h // 4:].mean()) if h >= 4 else m
    # small bright spots in a dark picture = lamps / candles / windows at night
    spots = _clip01((bright - 0.002) / 0.01) * _clip01((0.16 - bright) / 0.08)
    darkish = _clip01((45 - m) / 18) * _clip01((dark - 0.25) / 0.25)
    lamp = darkish * spots
    night = _clip01((30 - m) / 12) * _clip01((dark - 0.45) / 0.25) * (1 - spots * 0.7)
    sky = _clip01((top - rest - 6) / 12)
    day = _clip01((m - 42) / 15) * (0.4 + 0.6 * sky)
    return dict(night=night, lamp=lamp, day=day)


class Tracker:
    """Follows the kind of light through a scene (smoothly) - reset after a cut."""

    def __init__(self, smooth=SMOOTH):
        self.smooth, self.cur = smooth, None

    def reset(self):
        self.cur = None

    def update(self, L, cut=False):
        s = scores(L)
        if cut or self.cur is None:
            self.cur = dict(s)
        else:
            k = self.smooth
            self.cur = {n: k * self.cur[n] + (1 - k) * s[n] for n in s}
        return dict(self.cur)


def _blur(x, k):
    """Box blur on numpy (H,W) or torch (N,1,H,W)."""
    if hasattr(x, "new_tensor"):
        import torch.nn.functional as F
        return F.avg_pool2d(x, 2 * k + 1, stride=1, padding=k, count_include_pad=False)
    import cv2
    x = np.asarray(x, np.float32)
    flat = x.reshape((-1,) + x.shape[-2:])
    return np.stack([cv2.blur(np.ascontiguousarray(p), (2 * k + 1, 2 * k + 1)) for p in flat]).reshape(x.shape)


def adjust(L, ab, s, strength=STRENGTH):
    """Light-aware nudge. L (...,1,H,W) / ab (...,2,H,W) numpy or torch (one picture or a batch with the SAME
    light s = dict(night, lamp, day)). -> new ab."""
    k = float(strength)
    if k <= 0 or not s or max(s.values()) < 0.05:
        return ab
    a, b = ab[..., 0:1, :, :], ab[..., 1:2, :, :]
    sh = ((55.0 - L) / 55.0).clip(0, 1)                      # shadows .. midtones
    hi = ((L - 60.0) / 40.0).clip(0, 1)                      # highlights
    n, lp, d = s.get("night", 0) * k, s.get("lamp", 0) * k, s.get("day", 0) * k
    if n > 0:                                                # 🌙 moonlight: cool blue shadows, calmer colour
        calm = 1.0 - 0.18 * n
        a = a * calm - 1.0 * n * sh
        b = b * calm - 6.0 * n * sh
    if lp > 0:                                               # 🕯 warm glow spreading from the bright spots
        bright = ((L - 70.0) / 20.0).clip(0, 1)
        r = max(2, int(L.shape[-1] / 24))
        glow = _blur(bright, r) * 3.0
        glow = glow.clip(0, 1)
        a = a + lp * (4.0 * glow + 1.0 * sh)
        b = b + lp * (11.0 * glow + 2.5 * sh)
    if d > 0:                                                # ☀ sunlit highlights, skylight shadows
        a = a + 0.8 * d * hi
        b = b + 3.0 * d * hi - 2.0 * d * sh * (1 - hi)
    if hasattr(ab, "new_tensor"):
        import torch
        return torch.cat([a, b], -3).clamp(-127, 127)
    return np.concatenate([a, b], -3).clip(-127, 127).astype(np.float32)


def name(s):
    """Short text for the log: the strongest kind of light."""
    if not s:
        return "normal"
    k = max(s, key=s.get)
    if s[k] < 0.3:
        return "normal"
    return {"night": "🌙 night", "lamp": "🕯 lamp / candle-light", "day": "☀ daylight"}[k]
