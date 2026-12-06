# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎨 Auto colour correction for every picture tab, with presets for your taste.

The video is measured once (12 frames spread over the film): colour cast on the near-grey parts,
black and white points, and colourfulness. From that and the preset, one FFmpeg filter chain is made
(white balance → levels → contrast/saturation → warmth) that is applied while the video is decoded -
the same correction for the whole film, so nothing flickers. Black & white video only gets levels/contrast."""
import os

import numpy as np

from . import ffmpeg_io as fio

OFF = "Off"
DEFAULT = "✓ Natural (recommended)"
# wb = white-balance strength, levels = black/white point strength, sat = colour strength (x the auto value),
# contrast, warm = -1 cool .. +1 warm, target = natural colourfulness to aim for
PRESETS = {
    OFF: None,
    DEFAULT: dict(wb=1.0, levels=0.8, sat=1.0, contrast=1.0, warm=0.0, target=0.30,
                  note="Neutral whites and greys, true blacks, natural colour strength. Looks like a well "
                       "exposed modern camera."),
    "Vivid": dict(wb=1.0, levels=1.0, sat=1.2, contrast=1.06, warm=0.0, target=0.36,
                  note="Rich, punchy colour and a bit more contrast - great on TVs and for animation."),
    "Warm cinematic": dict(wb=0.8, levels=0.8, sat=1.05, contrast=1.05, warm=0.5, target=0.31,
                           note="Golden, cosy cinema look: warm skin and highlights, deeper contrast."),
    "Cool & clean": dict(wb=1.0, levels=0.9, sat=1.0, contrast=1.03, warm=-0.4, target=0.29,
                         note="Crisp, slightly blue modern look - clean whites, cool shadows."),
    "Soft film look": dict(wb=0.7, levels=0.5, sat=0.9, contrast=0.95, warm=0.15, target=0.26,
                           note="Gentle contrast and softer colour like classic film stock."),
    "Faded film repair": dict(wb=1.0, levels=1.0, sat=1.3, contrast=1.08, warm=0.0, target=0.33,
                              note="For faded 1950s-80s colour film: removes the red/magenta or yellow cast, "
                                   "restores lost colour and contrast."),
    "Skin-friendly (gentle)": dict(wb=0.6, levels=0.6, sat=0.95, contrast=1.0, warm=0.1, target=0.28,
                                   note="Light-touch correction that keeps faces natural - for interviews, "
                                        "home videos and close-ups."),
}
HELP = ("🎨 Automatic colour correction. The video is measured (colour cast, black & white points, colour "
        "strength) and corrected with the preset you choose - the same correction for the whole video, so "
        "nothing flickers. Presets:\n" + "\n".join(f"• {k}: {v['note']}" for k, v in PRESETS.items() if v)
        + "\n• Off: colours are left exactly as they are.")


def names():
    return list(PRESETS)


def measure(path, samples=12, log=None):
    """-> dict(gains (r,g,b), lo, hi, sat, bw) measured on frames spread over the video."""
    info = fio.probe(path)
    sc = min(1.0, 320.0 / max(info.width, 1))
    small = f"scale={max(2, int(info.width * sc) // 2 * 2)}:-2"
    pix = []
    for i in range(samples):
        t = info.duration * (0.05 + 0.9 * i / max(1, samples - 1))
        f = fio.read_frame_at(info, t, pre=small)
        if f is not None:
            pix.append(f.reshape(-1, 3).astype(np.float32) / 255.0)
    if not pix:
        raise RuntimeError("could not read frames for colour measurement")
    p = np.concatenate(pix)
    Y = p @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mx, mn = p.max(1), p.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    bw = float(np.median(sat)) < 0.04 and float(np.percentile(sat, 95)) < 0.12
    lo, hi = float(np.percentile(Y, 0.5)), float(np.percentile(Y, 99.5))
    # colour cast from the near-grey, mid-bright pixels (walls, roads, white clothes, sky haze)
    near = (sat < 0.25) & (Y > 0.12) & (Y < 0.9)
    if near.mean() > 0.02:
        mean = p[near].mean(0)
    else:
        mean = p[(Y > 0.1) & (Y < 0.9)].mean(0) if ((Y > 0.1) & (Y < 0.9)).any() else p.mean(0)
    gains = mean.mean() / np.maximum(mean, 1e-3)
    gains = np.clip(gains, 0.75, 1.33)
    coloured = sat[(Y > 0.1) & (Y < 0.95)]
    m = dict(gains=tuple(float(g) for g in gains), lo=lo, hi=hi,
             sat=float(np.median(coloured)) if coloured.size else 0.0, bw=bw)
    if log:
        log(f"🎨 Colour measured: cast R{gains[0]:.2f} G{gains[1]:.2f} B{gains[2]:.2f}, black {lo:.2f}, "
            f"white {hi:.2f}, colour {m['sat']:.2f}" + (" (black & white)" if bw else ""))
    return m


def build(m, preset):
    """Measurement + preset -> FFmpeg filter chain ('' = nothing to do)."""
    p = PRESETS.get(preset)
    if not p:
        return ""
    parts = []
    if not m["bw"] and p["wb"] > 0:
        g = [1 + (x - 1) * p["wb"] for x in m["gains"]]
        if max(abs(x - 1) for x in g) > 0.01:
            parts.append(f"colorchannelmixer=rr={g[0]:.3f}:gg={g[1]:.3f}:bb={g[2]:.3f}")
    lo = min(0.2, max(0.0, m["lo"] - 0.01)) * p["levels"]
    hi = 1 - (1 - max(0.7, min(1.0, m["hi"] + 0.01))) * p["levels"]
    if lo > 0.005 or hi < 0.995:
        parts.append(f"colorlevels=rimin={lo:.3f}:gimin={lo:.3f}:bimin={lo:.3f}"
                     f":rimax={hi:.3f}:gimax={hi:.3f}:bimax={hi:.3f}")
    sat = 1.0
    if not m["bw"]:
        auto = (p["target"] / max(m["sat"], 0.05)) ** 0.5            # half-way to natural colourfulness
        sat = float(np.clip(auto, 0.85, 1.35)) * p["sat"]
        sat = float(np.clip(sat, 0.7, 1.6))
    if abs(sat - 1) > 0.01 or abs(p["contrast"] - 1) > 0.005:
        parts.append(f"eq=contrast={p['contrast']:.3f}:saturation={sat:.3f}")
    if p["warm"] and not m["bw"]:
        w = 0.06 * p["warm"]
        parts.append(f"colorbalance=rs={w / 2:.3f}:bs={-w / 2:.3f}:rm={w:.3f}:bm={-w:.3f}:rh={w / 2:.3f}:bh={-w / 2:.3f}")
    return ",".join(parts)


_CACHE = {}


def filter_for(path, preset, log=None):
    """FFmpeg chain for this video and preset (measured once per file)."""
    if not preset or preset == OFF or preset not in PRESETS:
        return ""
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    if key not in _CACHE:
        try:
            _CACHE[key] = measure(path, log=log)
        except Exception as e:      # noqa
            if log:
                log(f"🎨 Colour correction skipped ({type(e).__name__}: {str(e)[:80]})")
            return ""
    chain = build(_CACHE[key], preset)
    if log and chain:
        log(f"🎨 Colour correction '{preset}': {chain}")
    return chain


def suggest(path, log=None):
    """Pick the preset that suits this video -> (preset, reason)."""
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    m = _CACHE.get(key) or measure(path, log=log)
    _CACHE[key] = m
    cast = max(abs(g - 1) for g in m["gains"])
    if m["bw"]:
        return (DEFAULT if (m["lo"] > 0.06 or m["hi"] < 0.9) else OFF,
                "black & white: only black and white points are corrected (colour comes from Colorize)")
    if m["sat"] < 0.14 and (m["lo"] > 0.08 or cast > 0.06):
        return "Faded film repair", "faded colour, greyish blacks or a colour cast - typical of old colour film"
    if cast > 0.04 or m["lo"] > 0.06 or m["hi"] < 0.88 or m["sat"] < 0.2:
        return DEFAULT, f"colour cast {cast:.0%}, black {m['lo']:.2f}, white {m['hi']:.2f}, colour {m['sat']:.2f}"
    return OFF, "colours are already well balanced"


def combine(*chains):
    return ",".join(c for c in chains if c)


# ---- Colorize tab: same presets steer the colour correction after the AI (autocolor.py)
def autocolor_params(preset, intensity=1.0):
    """-> (target colourfulness, gain limits, extra warmth, extra saturation, intensity) for autocolor."""
    p = PRESETS.get(preset)
    if not p or intensity <= 0:
        return None
    # warmth and colour strength a little stronger than the FFmpeg version, so each preset looks the way it is
    # described after the colour AI (the AI's own colours are calmer than a real camera's)
    return dict(target=17.0 * p["target"] / 0.30, sat=1.0 + (p["sat"] - 1.0) * 1.5, warm=p["warm"] * 0.8,
                wb=p["wb"], intensity=float(intensity))


# 🎨 the 12 examples of corrected colour offered on the Colorize tab: (preset, intensity, title, what it does)
EXAMPLES = [
    (DEFAULT, 0.5, "Natural - gentle", "A light touch: only the worst colour cast is taken out."),
    (DEFAULT, 1.0, "Natural", "Neutral whites and greys, natural colour strength. The recommended choice."),
    (DEFAULT, 1.5, "Natural - strong", "A firmer clean-up: whites fully neutral, colours a bit fuller."),
    ("Vivid", 1.0, "Vivid", "Rich, punchy colour and a little more contrast."),
    ("Vivid", 1.6, "Extra vivid", "Bold, saturated colour - for TVs and animation."),
    ("Warm cinematic", 1.0, "Warm cinematic", "Golden, cosy cinema look with warm skin."),
    ("Cool & clean", 1.0, "Cool & clean", "Crisp, slightly blue modern look."),
    ("Soft film look", 1.0, "Soft film", "Gentle colour like classic film stock."),
    ("Skin-friendly (gentle)", 1.0, "Skin-friendly", "Keeps faces natural; everything else lightly corrected."),
    ("Faded film repair", 1.0, "Rich restore", "Strong colour and contrast - for washed-out results."),
    ("Warm cinematic", 1.6, "Golden glow", "Extra warm, golden light - sunsets, candle-lit and nostalgic scenes."),
    (DEFAULT, 2.0, "Maximum clean-up", "The strongest correction: every cast removed, fullest natural colour."),
]
