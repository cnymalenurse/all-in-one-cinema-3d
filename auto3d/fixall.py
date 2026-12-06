# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🪄 Fix All - Claude's self-tuning video repair system.

It is not a single network trained from scratch (that needs millions of videos and days on big
GPUs). It is an AI *system* built on top of the free models in this program:

  1. DIAGNOSE  - 🔍 Smart analysis: real resolution, grain, compression, B&W, animation, shake,
                 interlacing, frame rate, sound problems.
  2. TUNE      - on sample frames from the video it tries several correction strengths and models,
                 scores every result with a no-reference picture-quality score (below) and keeps
                 the best one. Each video gets settings fitted to IT, not a generic preset.
  3. REPAIR    - runs the chain in the right order with the tuned settings:
                 stabilise -> dust/scratch/flicker repair -> AI denoise + upscale (Real-ESRGAN)
                 -> faces (GFPGAN) -> colour for B&W (DDColor) -> smooth motion (RIFE)
                 -> sound repair + surround (FFmpeg / Demucs).

Quality score (higher = better), measured on the luma of a frame:
  + detail    : gradient energy of real edges (log scale, saturates - more is not always better)
  - noise     : residual left after a 3x3 median (grain / noise still visible)
  - blocks    : 8x8 compression block edges
  - halos     : overshoot / ringing around strong edges (the classic over-sharpening artifact)
  - plastic   : flat, texture-less regions on surfaces that had texture (over-denoising / waxy)
"""
import numpy as np

# weights of the quality score - chosen so that each term matters at its typical size
W = dict(detail=1.0, noise=1.3, blocks=0.6, halos=0.9, plastic=2.0)


def _luma(rgb):
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def _median3(y):
    p = np.pad(y, 1, mode="edge")
    stack = [p[i:i + y.shape[0], j:j + y.shape[1]] for i in range(3) for j in range(3)]
    return np.median(np.stack(stack), 0)


def _box(y, r):
    k = 2 * r + 1
    c = np.cumsum(np.cumsum(np.pad(y, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def measures(rgb, ref=None):
    """Measurements of a frame (0..255). ref = the unprocessed frame at the same size.
    Grain is kept out of 'detail', 'plastic' and 'halos' by working on median-filtered copies."""
    y = _luma(np.asarray(rgb, np.float32))
    ym = _median3(y)                                   # same picture without grain
    gx, gy = np.diff(ym, axis=1)[:-1], np.diff(ym, axis=0)[:, :-1]
    grad = np.hypot(gx, gy)
    strong = grad > np.percentile(grad, 96)
    detail = float(np.log1p(grad[strong].mean())) if strong.any() else 0.0
    # noise: Immerkaer-style - spread of (y - median) in flat areas
    flat = grad < np.percentile(grad, 40)
    resid = (y - ym)[:-1, :-1]
    noise = float(np.median(np.abs(resid[flat]))) * 1.4826 if flat.any() else 0.0
    dx = np.abs(np.diff(ym, axis=1))
    w8 = dx.shape[1] - dx.shape[1] % 8
    cols = dx[:, :w8].reshape(dx.shape[0], -1, 8).mean((0, 1))
    blocks = float(max(0.0, cols[7] / (cols[:7].mean() + 1e-6) - 1.0))
    halos = plastic = 0.0
    if ref is not None:
        r = _median3(_luma(np.asarray(ref, np.float32)))
        lp = _box(r, 2)
        # halos: near edges, sharpening that goes FURTHER from the smooth picture than the original did
        near = np.zeros_like(strong)
        near[:, 1:] |= strong[:, :-1]
        near[:, :-1] |= strong[:, 1:]
        near |= strong
        extra = np.maximum(np.abs(ym - lp) - np.abs(r - lp) - 2.0, 0)[:-1, :-1]
        halos = float(extra[near].mean()) if near.any() else 0.0
        # plastic: real texture (medium detail areas of the original) that disappeared
        tex_r = np.abs(r - lp)
        tex_y = np.abs(ym - _box(ym, 2))
        mid = (tex_r > np.percentile(tex_r, 50)) & (tex_r < np.percentile(tex_r, 95))
        if mid.any():
            plastic = float(max(0.0, 1.0 - tex_y[mid].mean() / (tex_r[mid].mean() + 1e-6)))
    return dict(detail=detail, noise=noise, blocks=blocks, halos=halos, plastic=plastic)


def score(rgb, ref=None):
    m = measures(rgb, ref)
    return (W["detail"] * m["detail"] - W["noise"] * np.log1p(m["noise"]) - W["blocks"] * m["blocks"]
            - W["halos"] * np.log1p(m["halos"]) - W["plastic"] * m["plastic"] ** 1.5), m


def tune(render, refs, candidates, log=print, label="setting"):
    """render(params, frame_index) -> processed frame; refs: unprocessed frames at output size.
    Returns (best params, table of (params, mean score))."""
    table = []
    for p in candidates:
        try:
            sc = float(np.mean([score(render(p, i), refs[i])[0] for i in range(len(refs))]))
        except Exception as e:      # noqa
            log(f"  Fix All: {label} {p} failed ({type(e).__name__})")
            continue
        table.append((p, sc))
    if not table:
        return None, []
    best = max(table, key=lambda t: t[1])
    log(f"  Fix All tuned {label}: " + ", ".join(f"{_fmt(p)}={s:.2f}" for p, s in table) + f"  ->  {_fmt(best[0])}")
    return best[0], table


def _fmt(p):
    return "/".join(f"{k}:{v}" for k, v in p.items()) if isinstance(p, dict) else str(p)


# ---------------------------------------------------------------- tuning on a real video
def tune_video(path, a, restore_settings, device_log=print, samples=3):
    """Find the best AI denoise / sharpen / model for this video by trying them on sample frames.
    Returns a dict of RestoreSettings overrides (empty if tuning isn't possible)."""
    import torch
    import torch.nn.functional as F
    from . import ffmpeg_io as fio
    from .restore import RestoreSettings, Restorer
    info = fio.probe(path)
    starts = [int(info.duration * float(info.fps) * f) for f in np.linspace(0.2, 0.8, samples)]
    clips = [c for c in fio.read_clips(info, starts, 3, workers=3) if c is not None and len(c) == 3]
    if not clips:
        return {}
    base = RestoreSettings.from_dict(restore_settings.to_dict())
    base.auto, base.stabilize, base.faces, base.hdr = False, False, 0.0, 0
    eng = Restorer(base, log=lambda m: None)
    eng.s.dust = eng.s.scratches = eng.s.deflicker = 0.0
    eng._prepare(info)
    H, W_ = eng.out_size
    dev = eng.device
    frames = [[torch.from_numpy(f).to(dev).permute(2, 0, 1)[None].float() / 255.0 for f in c] for c in clips]
    refs = [(F.interpolate(c[1], size=(H, W_), mode="bicubic", align_corners=False).clamp(0, 1)[0] * 255)
            .permute(1, 2, 0).cpu().numpy() for c in frames]
    from .restore import build_ai

    def render(p, i):
        eng.s.denoise, eng.s.sharpen = p["denoise"], p["sharpen"]
        eng.s.model = p.get("model", eng.s.model)
        eng.net = build_ai(p["denoise"], dev, eng.hw.fp16 and eng.hw.backend == "cuda", lambda m: None,
                           model=eng.s.model)
        eng.reset()
        c = frames[i]
        y = eng.restore_frame(c[0], c[1], c[2], True)
        return (y[0].clamp(0, 1) * 255).permute(1, 2, 0).cpu().numpy()

    out = {}
    with torch.inference_mode():
        model = "anime" if a["upscale"]["model"] == "anime" else "general"
        best, _ = tune(render, refs, [dict(denoise=d, sharpen=0.15, model=model) for d in (0.25, 0.5, 0.75, 0.95)],
                       device_log, "AI denoise")
        if best:
            out["denoise"] = best["denoise"]
        best, _ = tune(render, refs, [dict(denoise=out.get("denoise", 0.5), sharpen=s, model=model)
                                      for s in (0.0, 0.15, 0.3, 0.45)], device_log, "sharpening")
        if best:
            out["sharpen"] = best["sharpen"]
        if model == "general" and getattr(eng.hw, "vram_gb", 0) >= 6:
            best, _ = tune(render, refs, [dict(denoise=out.get("denoise", 0.5), sharpen=out.get("sharpen", 0.15),
                                               model=m) for m in ("general", "x4plus")], device_log, "AI model")
            if best:
                out["model"] = best["model"]
        else:
            out["model"] = model
    return out
