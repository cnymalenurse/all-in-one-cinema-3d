# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""✨ One-click fix for the Upscale tab: look at a video and choose every setting it needs.

Measures (on sample spots of the video):
  real resolution (blown-up DVD/VHS?), grain/noise level, compression blockiness, interlacing,
  washed-out contrast, cartoon vs live action, very low frame rate (silent films), bitrate.
Then picks: output size, AI model, AI denoise, sharpening, the FFmpeg clean-up filters and the
frame rate - and says why, in plain words."""
import os

import numpy as np

from . import ffmpeg_io as fio
from .trueres import detect as detect_true_res

# keep in sync with tools_gui.DENOISE / EXTRA_FILTERS keys
DEN_OFF, DEN_LIGHT, DEN_MED, DEN_STRONG = ("Off", "Light (hqdn3d)", "Medium (hqdn3d)",
                                           "Strong temporal (atadenoise)")


def _clips(info, n=6, length=5):
    starts = [int(info.duration * float(info.fps) * (0.1 + 0.8 * i / max(n - 1, 1))) for i in range(n)]
    return [c for c in fio.read_clips(info, starts, length, workers=4) if c is not None and len(c) >= 3]


def noise_sigma(clip):
    """Grain/noise level (0-255 units): difference from the temporal median on still areas."""
    st = np.stack([c[::2, ::2].mean(2) for c in clip]).astype(np.float32)
    med = np.median(st, 0)
    res = np.abs(st[len(st) // 2] - med)
    motion = np.abs(st[-1] - st[0])
    still = motion < 6
    if still.mean() < 0.05:
        return None
    return float(np.median(res[still]) * 1.4826 * 1.25)


def blockiness(gray):
    """>1.25 = visible 8x8 compression blocks."""
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    w = dx.shape[1] - dx.shape[1] % 8
    cols = dx[:, :w].reshape(dx.shape[0], -1, 8).mean((0, 1))
    return float(cols[7] / (np.mean(cols[:7]) + 1e-6))


def cartoon_score(rgb):
    """Fraction of flat-colour area (cartoons/anime are mostly flat regions with hard edges)."""
    g = rgb[::2, ::2].astype(np.float32).mean(2)
    gx, gy = np.abs(np.diff(g, axis=1))[:-1], np.abs(np.diff(g, axis=0))[:, :-1]
    grad = gx + gy
    flat = (grad < 1.5).mean()
    edges = (grad > 40).mean()
    return float(flat if edges > 0.01 else 0.0)


def contrast(rgb):
    y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return float(np.percentile(y, 98) - np.percentile(y, 2))


def recommend(path, log=None):
    """-> dict(settings for the Upscale tab, reasons=[...])."""
    info = fio.probe(path)
    clips = _clips(info)
    frames = [c[len(c) // 2] for c in clips]
    tr = detect_true_res(info)
    true_h = tr["true_h"] if tr["upscaled"] else info.height
    sig = [v for v in (noise_sigma(c) for c in clips) if v is not None]
    sigma = float(np.median(sig)) if sig else 2.0
    blocks = float(np.median([blockiness(f.mean(2)) for f in frames])) if frames else 1.0
    cartoon = float(np.median([cartoon_score(f) for f in frames])) if frames else 0.0
    con = float(np.median([contrast(f) for f in frames])) if frames else 200.0
    bpp = (os.path.getsize(path) * 8 / max(info.duration, 1)) / max(info.width * info.height * float(info.fps), 1)
    r, why = {}, []

    # ---- output size: about 2x the REAL detail, never more than ~2.5x (more looks artificial)
    if true_h <= 400:
        r["upscale"] = "HD 720p" if true_h <= 300 else "Full HD 1080p"
    elif true_h <= 600:
        r["upscale"] = "Full HD 1080p"
    elif true_h <= 800:
        r["upscale"] = "2K 1440p"
    elif info.height < 2000:
        r["upscale"] = "4K 2160p"
    else:
        r["upscale"] = "Keep original size"
    why.append(f"Real detail ≈ {true_h}p" + (f" (the file is {info.height}p but was enlarged before)"
                                             if tr["upscaled"] else "") + f" → {r['upscale']}.")
    # ---- AI model
    r["model"] = "anime" if cartoon > 0.55 else "general"
    why.append("Looks like animation → Real-ESRGAN AnimeVideo." if r["model"] == "anime"
               else "Live action → Real-ESRGAN General.")
    # ---- 🎞 multi-frame detail (tested on true 1080p film: clearly more real detail than one frame alone)
    r["multiframe"] = 0.5 if r["model"] == "anime" else 1.0
    why.append(f"🎞 Multi-frame detail {r['multiframe']:.0%}: up to 5 frames before and after (same shot only) are "
               "lined up and merged, so real detail stays and grain cancels out"
               + ("." if r["model"] == "anime" else ", then gently de-blurred."))
    r["faces"] = 0.0 if r["model"] == "anime" else 0.4
    if r["faces"]:
        why.append("Live action → face restoration 40% on automatically (eyes, mouths, skin).")
    # ---- denoise / sharpen from grain level
    if sigma > 6:
        r["denoise"], r["sharpen"], r["ff_denoise"] = 0.8, 0.05, DEN_MED
        why.append(f"Heavy grain/noise (level {sigma:.1f}) → strong AI denoise + medium FFmpeg denoise.")
    elif sigma > 3:
        r["denoise"], r["sharpen"], r["ff_denoise"] = 0.6, 0.1, DEN_LIGHT
        why.append(f"Visible grain (level {sigma:.1f}) → moderate denoise, light sharpening.")
    else:
        r["denoise"], r["sharpen"], r["ff_denoise"] = 0.35, 0.2, DEN_OFF
        why.append(f"Clean picture (noise level {sigma:.1f}) → light denoise keeps natural texture.")
    # ---- clean-up filters
    # compression artifacts only happen when bits are scarce, so both signs are required
    f = dict(deint=bool(info.interlaced), deblock=(blocks > 1.3 and bpp < 0.12) or bpp < 0.03,
             deband=bpp < 0.06, dedot=bool(info.interlaced) and info.height <= 576, levels=con < 140,
             chroma=info.height <= 576 and sigma > 3, cas=False,
             grain=r["denoise"] >= 0.6 and true_h <= 576)
    r["flags"] = f
    if f["deint"]:
        why.append("Interlaced video → deinterlace.")
    if f["deblock"]:
        why.append(f"Compression blocks visible (score {blocks:.2f}) → remove blockiness.")
    if f["deband"]:
        why.append(f"Low bitrate ({bpp:.3f} bits/pixel) → remove colour banding.")
    if f["dedot"]:
        why.append("Analog (VHS/TV) source → remove dot crawl.")
    if f["levels"]:
        why.append(f"Washed-out contrast ({con:.0f}/255) → auto levels.")
    if f["chroma"]:
        why.append("Old tape colour noise → chroma clean-up.")
    if f["grain"]:
        why.append("Strong cleaning on old footage → fine film grain added back so it doesn't look plastic.")
    # ---- frame rate: keep, except very low rates (silent films, 8/16 mm) which judder badly
    fps = float(info.fps)
    if fps < 20:
        r["fps_choice"], r["target_fps"], r["fps_method"] = "24 (cinema)", "24", "rife"
        why.append(f"Very low frame rate ({fps:.2f} fps) → 24 fps with RIFE AI in-between frames "
                   "(same running time, smoother motion).")
    else:
        r["fps_choice"], r["target_fps"], r["fps_method"] = "Keep original (recommended)", "", "rife"
        why.append(f"Frame rate {fps:.3f} fps kept.")
    r["reasons"] = why
    r["label"] = f"✨ Auto: {r['upscale']}, {('anime' if r['model'] == 'anime' else 'live action')}, " \
                 f"denoise {r['denoise']:.0%}"
    if log:
        log(f"One-click fix for {os.path.basename(path)}: " + " ".join(why))
    return r
