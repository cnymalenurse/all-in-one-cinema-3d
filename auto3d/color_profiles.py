# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Reference colorizer profiles.

ONE clear frame of the film is colorized - automatically (🤖 Claude Colorizer AI, see reference_engines.py) or by you outside the program (e.g. in ChatGPT
in your browser) and imported.
A profile is learned from that image: for 16 lightness bands (deep shadows ... highlights) the mean
and spread of its colour (Lab a/b). During colorization the AI's colours are re-mapped band by band
to the reference palette (luminance-conditioned colour transfer, smoothly interpolated between
bands), so the whole film takes on the look the operator approved.
Because generated images are never pixel-identical to the source frame, the profile learns the
palette instead of copying pixels."""
import json
import os
import re
import shutil
import time

import numpy as np
from PIL import Image

from .colorspace import _xp, rgb_to_lab
from .config import FOLDERS

PROFILE_DIR = os.path.join(FOLDERS["models"], "colorize", "profiles")
BANDS = 16
PROFILE_PREFIX = "📷 Profile: "
REF_PROFILE = "Reference Image"    # colorizer option 9 (the colorized reference frame)
OLD_REF_PROFILE = "ChatGPT Image"   # its name in earlier versions - renamed on start


def _migrate():
    """Earlier versions called option 9 "Reference Image": keep the user's picture under the new name."""
    old, new = os.path.join(PROFILE_DIR, OLD_REF_PROFILE), os.path.join(PROFILE_DIR, REF_PROFILE)
    try:
        if os.path.isdir(old) and not os.path.exists(new):
            shutil.move(old, new)
            p = os.path.join(new, "profile.json")
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            d["name"] = REF_PROFILE
            with open(p, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
    except Exception:
        pass


def has_reference():
    return os.path.exists(os.path.join(PROFILE_DIR, REF_PROFILE, "profile.json"))


def style_options(styles):
    """The colorizer's style list: the 12 styles + 'Reference Image' 'Reference Image' when it exists."""
    return list(styles) + ([REF_PROFILE] if has_reference() else [])


def other_profiles():
    return [p for p in list_profiles() if p != REF_PROFILE]

COLORIZE_PROMPT = (
    "Colorize this black-and-white film frame so it looks like a real colour photograph taken at the time. "
    "Keep the image EXACTLY the same - same composition, framing, faces, expressions, objects, lighting, "
    "shadows, film grain and size. Do not add, remove, move, sharpen or restyle anything; only add colour. "
    "Use natural, believable, period-accurate colours: varied real skin tones with warmth in lips and cheeks, "
    "natural hair colours, realistic fabric colours for clothing, real wood, brick, stone, metal and paint "
    "colours, green plants, a natural sky. Keep colours subtle and true to life - not oversaturated, not "
    "sepia, no colour cast. Return the image at the same resolution.")


def _slug(name):
    return re.sub(r"[^A-Za-z0-9 _.-]", "_", name).strip()[:40] or "profile"


def learn(ref_rgb):
    """ref_rgb: uint8 HxWx3 colour image -> profile dict (per-band a/b mean + std)."""
    img = ref_rgb.astype(np.float32) / 255.0
    step = max(1, int(np.ceil(max(img.shape[:2]) / 720)))
    img = img[::step, ::step]
    lab = rgb_to_lab(img.transpose(2, 0, 1)[None])[0]
    L, a, b = lab[0].ravel(), lab[1].ravel(), lab[2].ravel()
    centres = (np.arange(BANDS) + 0.5) * 100.0 / BANDS
    mean = np.zeros((BANDS, 2), np.float32)
    std = np.ones((BANDS, 2), np.float32)
    count = np.zeros(BANDS, np.float32)
    idx = np.clip((L / 100.0 * BANDS).astype(int), 0, BANDS - 1)
    for k in range(BANDS):
        m = idx == k
        count[k] = m.sum()
        if count[k] >= 30:
            mean[k] = [a[m].mean(), b[m].mean()]
            std[k] = [max(a[m].std(), 1.0), max(b[m].std(), 1.0)]
    # fill empty bands from their neighbours so every brightness has a palette
    have = np.where(count >= 30)[0]
    if len(have) == 0:
        raise ValueError("The image has no usable colour.")
    for k in range(BANDS):
        if count[k] < 30:
            j = have[np.argmin(np.abs(have - k))]
            mean[k], std[k] = mean[j], std[j]
    colourful = float(np.sqrt(a ** 2 + b ** 2).mean())
    if colourful < 2.0:
        raise ValueError("This image looks black & white - import the COLORIZED version.")
    return dict(bands=BANDS, centres=centres.tolist(), mean=mean.tolist(), std=std.tolist(),
                count=count.tolist(), colourfulness=colourful)


def learn_many(refs):
    """🖼 Several colour stills of ONE film -> one profile: the colour statistics of all of them pooled (each band's
    mean and spread over every still, weighted by how much of the still is at that brightness) - so indoor and outdoor
    scenes, faces and sets all count."""
    profs = []
    for r in refs:
        try:
            profs.append(learn(r))
        except ValueError:
            continue
    if not profs:
        raise ValueError("None of the pictures has usable colour - import COLORIZED / colour stills.")
    if len(profs) == 1:
        return profs[0]
    B = profs[0]["bands"]
    n = np.array([p["count"] for p in profs], np.float64)[..., None]          # (P, B, 1)
    m = np.array([p["mean"] for p in profs], np.float64)
    sd = np.array([p["std"] for p in profs], np.float64)
    N = np.maximum(n.sum(0), 1)
    mean = (n * m).sum(0) / N
    var = (n * (sd ** 2 + m ** 2)).sum(0) / N - mean ** 2
    std = np.sqrt(np.maximum(var, 1.0))
    have = n.sum(0)[:, 0] >= 30
    for k in range(B):                               # bands no still has: from the nearest band that has colour
        if not have[k] and have.any():
            j = np.where(have)[0][np.argmin(np.abs(np.where(have)[0] - k))]
            mean[k], std[k] = mean[j], std[j]
    out = dict(profs[0])
    out.update(mean=mean.astype(np.float32).tolist(), std=std.astype(np.float32).tolist(),
               count=n.sum(0)[:, 0].tolist(), colourfulness=float(np.mean([p["colourfulness"] for p in profs])),
               stills=len(profs))
    return out


def _mosaic(imgs, width=960):
    """The stills side by side (the profile's picture)."""
    k = len(imgs)
    cols = min(3, k)
    rows = -(-k // cols)
    cw = width // cols
    tiles = []
    for im in imgs:
        t = Image.fromarray(im).copy()
        t.thumbnail((cw, cw))
        tiles.append(t)
    ch = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cw * cols, ch * rows), (20, 20, 20))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * cw + (cw - t.width) // 2, (i // cols) * ch + (ch - t.height) // 2))
    return np.asarray(sheet)


def create(name, ref_path, source_rgb=None):
    """Learn a profile from a colorized image file - or a LIST of colour stills of the film - and store it.
    Returns the profile name."""
    name = _slug(name)
    paths = list(ref_path) if isinstance(ref_path, (list, tuple)) else [ref_path]
    refs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    prof = learn_many(refs) if len(refs) > 1 else learn(refs[0])
    ref = refs[0] if len(refs) == 1 else _mosaic(refs[:9])
    ref_path = paths[0] if len(paths) == 1 else f"{len(paths)} stills"
    d = os.path.join(PROFILE_DIR, name)
    os.makedirs(d, exist_ok=True)
    Image.fromarray(ref).save(os.path.join(d, "reference.png"))
    if source_rgb is not None:
        Image.fromarray(source_rgb).save(os.path.join(d, "source.png"))
    prof.update(name=name, created=time.strftime("%Y-%m-%d %H:%M"), reference_file=os.path.basename(ref_path))
    with open(os.path.join(d, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=1)
    _CACHE.pop(name, None)       # a replaced profile must be reloaded
    return name


def make_reference(name):
    """Turn an existing profile into colorizer option 9 'Reference Image' (replaces the current one)."""
    if name == REF_PROFILE:
        return
    src, dst = os.path.join(PROFILE_DIR, name), os.path.join(PROFILE_DIR, REF_PROFILE)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.move(src, dst)
    p = os.path.join(dst, "profile.json")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    data["name"] = REF_PROFILE
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    _CACHE.pop(name, None)
    _CACHE.pop(REF_PROFILE, None)


def list_profiles():
    if not os.path.isdir(PROFILE_DIR):
        return []
    return sorted(n for n in os.listdir(PROFILE_DIR) if os.path.exists(os.path.join(PROFILE_DIR, n, "profile.json")))


def delete(name):
    shutil.rmtree(os.path.join(PROFILE_DIR, name), ignore_errors=True)
    _CACHE.pop(name, None)


def thumb(name, which="reference.png"):
    p = os.path.join(PROFILE_DIR, name, which)
    return Image.open(p).convert("RGB") if os.path.exists(p) else None


_CACHE = {}


def load(name):
    if name not in _CACHE:
        with open(os.path.join(PROFILE_DIR, name, "profile.json"), encoding="utf-8") as f:
            p = json.load(f)
        _CACHE[name] = dict(mean=np.asarray(p["mean"], np.float32), std=np.asarray(p["std"], np.float32),
                            bands=int(p["bands"]))
    return _CACHE[name]


def _band_lookup(table, L, xp):
    """Per-pixel parameters, smoothly interpolated between band centres. table (BANDS,2) -> (...,2,H,W)."""
    B = table.shape[0]
    t = (L / 100.0 * B - 0.5).clip(0, B - 1)
    if xp.__name__ == "numpy":
        i0 = np.floor(t).astype(np.int64)
        tab = table
    else:
        i0 = t.floor().long()
        tab = xp.as_tensor(table, dtype=L.dtype, device=L.device)
    i1 = (i0 + 1).clip(0, B - 1)
    w = t - i0
    v0 = tab[i0[..., 0, :, :]]          # (..., H, W, 2)
    v1 = tab[i1[..., 0, :, :]]
    v = v0 * (1 - w[..., 0, :, :, None]) + v1 * w[..., 0, :, :, None]
    return xp.moveaxis(v, -1, -3) if xp.__name__ == "numpy" else v.movedim(-1, -3)


def apply(L, ab, name, strength=1.0):
    """Re-map the AI colours (ab) to the profile's palette, band by band. L (...,1,H,W), ab (...,2,H,W).
    name: a profile name, or a palette dict (mean, std, bands) e.g. one scene's (scene_refs.py)."""
    if not name or strength <= 0:
        return ab
    p = name if isinstance(name, dict) else load(name)
    xp = _xp(L)
    B = p["bands"]
    # statistics of the AI colours per band (on a sub-sample for speed)
    Ls, abs_ = L[..., ::4, ::4], ab[..., ::4, ::4]
    idx = (Ls / 100.0 * B).clip(0, B - 1 - 1e-4)
    idx = np.floor(idx).astype(np.int64) if xp.__name__ == "numpy" else idx.floor().long()
    ai_mean = np.zeros((B, 2), np.float32)
    ai_std = np.ones((B, 2), np.float32)
    for k in range(B):
        m = idx == k
        n = int(m.sum())
        if n < 20:
            ai_mean[k], ai_std[k] = p["mean"][k], p["std"][k]   # no pixels -> neutral mapping
            continue
        for c in range(2):
            v = abs_[..., c:c + 1, :, :][m]
            ai_mean[k, c] = float(v.mean())
            ai_std[k, c] = max(float(v.std()), 1.0)
    gain = np.clip(p["std"] / ai_std, 0.4, 2.5).astype(np.float32)
    m_ai = _band_lookup(ai_mean, L, xp)
    m_ref = _band_lookup(p["mean"], L, xp)
    g = _band_lookup(gain, L, xp)
    mapped = (ab - m_ai) * g + m_ref
    s = float(np.clip(strength, 0, 1))
    return (ab * (1 - s) + mapped * s).clip(-127, 127)


_migrate()
