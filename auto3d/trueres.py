# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""True resolution detection: how much real detail a video has, whatever its pixel size says.

Many "1080p" files are really DVD or VHS video blown up. Upscaling those as if they were sharp
1080p wastes time and the AI sharpens the blur and the old scaler's artifacts. This module
measures the real detail level: a frame is shrunk by a factor and enlarged back; if almost no
detail is lost, the picture never had that detail. The biggest factor that loses (almost)
nothing gives the true resolution. Grain/noise is ignored by measuring on a lightly smoothed
copy and by using the median over several frames."""
import numpy as np
from PIL import Image, ImageFilter

FACTORS = [1.0, 1.2, 1.35, 1.5, 1.8, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]
COMMON = [240, 288, 360, 480, 576, 720, 900, 1080, 1440, 2160]


def _loss(gray, k):
    h, w = gray.shape
    img = Image.fromarray(gray)
    small = img.resize((max(8, int(round(w / k))), max(8, int(round(h / k)))), Image.LANCZOS)
    back = np.asarray(small.resize((w, h), Image.LANCZOS), np.float32)
    return float(np.abs(back - gray.astype(np.float32)).mean())


def frame_true_height(rgb):
    """True height of one (ideally temporally denoised) frame (uint8 HxWx3), or None."""
    g = np.asarray(Image.fromarray(rgb).convert("L"))
    h = g.shape[0]
    ref = _loss(g, 4.0)                  # what losing (nearly) all fine detail costs
    if ref < 0.4:                        # flat / dark frame - no information
        return None
    curve = [0.0] + [_loss(g, k) / ref for k in FACTORS[1:]]
    if curve[1] > 0.36:                  # loses real detail right away -> full resolution
        return float(h)
    # Grain makes the curve rise slowly and evenly. Real detail starts to disappear once the
    # shrink factor passes the true factor: that shows up as the first clear jump in the curve.
    slopes = []
    for i in range(2, len(FACTORS)):
        dk = np.log(FACTORS[i] / FACTORS[i - 1])
        slope = (curve[i] - curve[i - 1]) / dk
        if slopes and slope > 0.8 and slope > 1.8 * max(np.median(slopes), 0.05):
            return h / FACTORS[i - 1]
        slopes.append(slope)
    return float(h)                      # no clear jump: treat as genuine resolution


def _denoised(clip):
    """Temporal median of a few frames: removes grain, keeps the (static) picture detail."""
    return np.median(np.stack(clip), 0).astype(np.uint8)


def detect(info, samples=8, log=None):
    """Median true height over sample frames -> dict(true_h, scale, upscaled, label)."""
    from . import ffmpeg_io as fio
    starts = [int(info.duration * float(info.fps) * (0.08 + 0.84 * i / max(samples - 1, 1)))
              for i in range(samples)]
    vals = []
    for clip in fio.read_clips(info, starts, 7, workers=4):
        if clip is not None and len(clip) >= 3:
            v = frame_true_height(_denoised(clip))
            if v:
                vals.append(v)
    if not vals:
        return dict(true_h=info.height, scale=1.0, upscaled=False, sure=False, label=f"{info.height}p")
    th = float(np.median(vals))
    agree = float(np.mean([abs(v - th) / th < 0.15 for v in vals]))
    snap = min(COMMON, key=lambda c: abs(c - th))
    if abs(snap - th) / th < 0.12:
        th = snap
    th = min(th, info.height)
    upscaled = th < info.height * 0.8
    # only act on clear, consistent cases (e.g. a DVD blown up to 1080p): a wrong guess must never
    # throw away real detail, so borderline results are reported but not used
    sure = upscaled and info.height / th >= 1.8 and agree >= 0.75
    res = dict(true_h=int(round(th)), scale=info.height / th, upscaled=upscaled, sure=sure,
               label=f"about {int(round(th))}p" + (f" (file is {info.height}p - enlarged before)" if upscaled else ""))
    if log:
        log(f"True resolution: {res['label']}")
    return res
