# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺 More colour checks (version 1.3.0) for colour_qc - found on every frame, repaired with the colour only (the
brightness = every detail and all the shading is never changed):

  • TOO REDDISH - large areas of strong red, or a red cast over the frame (faces looking sunburnt, walls pink);
  • TOO GREENISH - large areas of strong, unnatural green (the weak murky green is green_haze.py's job);
  • PATCHY CLOTHING - suits, dresses, walls: one surface (no brightness edge inside it) with blotchy, changing
    colour. Repaired by making the colour even inside the surface's own edges - the shading stays, because only
    the colour is evened out, never the brightness;
  • UNNATURAL FACES - every face is found (YuNet face finder) and the colour of its skin is checked against real
    skin: real skin of every person on earth lies in a narrow band of hues (warm: between red and yellow) and
    of moderate colour strength. Grey, green, blue, purple, orange-red or over-strong faces are moved into that
    band - to the skin colour of the other faces in the same scene when there are good ones (a person looks the same
    in every shot) - each face keeps its own lighter / darker tone and all its shading;
  • COLOUR AGAINST THE LIGHT - real colours fade in deep shadows; colour that is too strong for the light it is in
    (glowing shadows) is brought back in line with the shading."""
import os
import threading

import numpy as np

RED_C, RED_SHARE = 50.0, 0.08          # strong red: colour strength, share of the frame (Lab: red ~ 40°)
CAST_C, CAST_SHARE = 24.0, 0.30        # red cast: moderate red (redder than skin) over a third of the frame
GREEN_C, GREEN_SHARE = 36.0, 0.08
PATCH_STD, PATCH_SHARE = 5.0, 0.03     # colour spread (Lab units) inside flat surfaces
SKIN_HUE = (40.0, 78.0)                # real skin hue (Lab hue angle: every skin tone lies about 45-70°)
SKIN_C = (7.0, 34.0)                   # and colour strength
FACE_EVERY = 4                         # faces are looked for on every 4th frame (they don't jump about)
_TL = threading.local()


def hue(a, b):
    return np.degrees(np.arctan2(b, a)) % 360.0


def _cv2():
    import cv2
    return cv2


# ------------------------------------------------------------------ red / green
def red_mask(a, b, c_min=RED_C, top=50.0):
    h, C = hue(a, b), np.hypot(a, b)
    return ((h >= 350) | (h < top)) & (C > c_min)


def green_mask(a, b, c_min=GREEN_C):
    h, C = hue(a, b), np.hypot(a, b)
    return (h > 110) & (h < 190) & (C > c_min)


def _tame(a, b, mask, cap):
    """Colour strength above `cap` brought back to it, softly - the hue (which colour) stays."""
    C = np.hypot(a, b)
    k = np.where(mask & (C > cap), cap / np.maximum(C, 1e-6), 1.0)
    k = np.clip(k * 0.7 + 0.3 * np.minimum(1.0, k * 1.15), 0.0, 1.0)
    return a * k, b * k


def fix_red(a, b):
    a, b = _tame(a, b, red_mask(a, b, RED_C * 0.8), RED_C * 0.9)
    cast = red_mask(a, b, CAST_C, top=40.0)
    if cast.mean() > CAST_SHARE:                         # a red cast over the frame: pulled towards neutral
        a = np.where(cast, a - 0.35 * (a - 0.0), a)
    return a, b


def fix_green(a, b):
    return _tame(a, b, green_mask(a, b, GREEN_C * 0.75), GREEN_C * 0.65)


# ------------------------------------------------------------------ patchy surfaces (clothing)
def _box(x, r):
    cv2 = _cv2()
    return cv2.blur(x, (2 * r + 1, 2 * r + 1))


def flat_mask(L, r=5):
    """Smooth surfaces: no brightness edge and little texture (a suit, a dress, a wall)."""
    cv2 = _cv2()
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    edge = _box(np.hypot(gx, gy), 2)
    tex = np.sqrt(np.maximum(_box(L * L, r) - _box(L, r) ** 2, 0))
    return (edge < 6.0) & (tex < 4.0)


def patch_mask(L, a, b, r=7):
    flat = flat_mask(L)
    sa = np.sqrt(np.maximum(_box(a * a, r) - _box(a, r) ** 2, 0))
    sb = np.sqrt(np.maximum(_box(b * b, r) - _box(b, r) ** 2, 0))
    C = np.hypot(_box(a, r), _box(b, r))
    return flat & (np.hypot(sa, sb) > PATCH_STD) & (C > 5)


def _guided(I, p, r, eps):
    mI, mp = _box(I, r), _box(p, r)
    cov = _box(I * p, r) - mI * mp
    var = _box(I * I, r) - mI * mI
    A = cov / (var + eps)
    B = mp - A * mI
    return _box(A, r) * I + _box(B, r)


def fix_patchy(L, a, b):
    """Even colour inside each surface's own edges; the brightness (shading) is untouched."""
    cv2 = _cv2()
    m = patch_mask(L, a, b)
    if not m.any():
        return a, b
    r = max(8, int(min(L.shape) / 10))                   # wide: a whole sleeve / jacket panel
    ga, gb = _guided(L, a, r, 4.0), _guided(L, b, r, 4.0)
    w = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3)
    w = np.clip(w * 1.5, 0, 1) * flat_mask(L, 3)
    return a * (1 - w) + ga * w, b * (1 - w) + gb * w


# ------------------------------------------------------------------ faces
def _faces():
    """One face finder per worker thread (it can't be shared); None when it isn't installed (never downloaded
    during a colour check)."""
    if not hasattr(_TL, "f"):
        _TL.f = None
        try:
            from .facerestore import FACE_DIR, YUNET
            if not os.path.exists(os.path.join(FACE_DIR, YUNET)):
                return None                             # (never downloaded here - download_models.bat installs it)
            from . import claude_color as cc
            f = cc.Faces(log=lambda m: None)
            _TL.f = f if f.det is not None else None
        except Exception:       # noqa
            _TL.f = None
    return _TL.f


def faces_in(L):
    f = _faces()
    if f is None:
        return []
    u8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    try:
        return f.find(u8)
    except Exception:       # noqa
        return []


def skin_target(ma, mb):
    """The nearest real-skin colour (a, b) to a face's average colour."""
    h, C = float(hue(np.float32(ma), np.float32(mb))), float(np.hypot(ma, mb))
    lo, hi = SKIN_HUE
    if not (lo <= h <= hi):                               # the nearer side of the band
        d_lo, d_hi = (lo - h) % 360, (h - hi) % 360
        h = lo + 3.0 if d_lo < d_hi else hi - 3.0        # (just inside the band)
        h = 0.5 * (lo + hi) if C < 6 else h               # (a grey face: the middle of real skin)
    C = float(np.clip(C, 12.0 if C < SKIN_C[0] else SKIN_C[0] + 1.0, SKIN_C[1] - 1.0))
    return C * np.cos(np.radians(h)), C * np.sin(np.radians(h))


def face_ok(ma, mb):
    h, C = float(hue(np.float32(ma), np.float32(mb))), float(np.hypot(ma, mb))
    return SKIN_HUE[0] <= h <= SKIN_HUE[1] and SKIN_C[0] <= C <= SKIN_C[1]


def face_masks(L):
    from .claude_color import face_mask
    H, W = L.shape
    out = []
    for lm in faces_in(L):
        m = face_mask([lm], H, W)
        if (m > 0.5).sum() > 30:
            out.append(m)
    return out


def bad_faces(L, a, b):
    """Share of the frame covered by faces whose skin colour is not real."""
    n = 0.0
    for m in face_masks(L):
        core = m > 0.5
        if not face_ok(float(a[core].mean()), float(b[core].mean())):
            n += float(core.mean())
    return n


def good_faces(L, a, b):
    """[(a, b)] average colour of every face whose skin looks real - the scene's own skin colour."""
    out = []
    for m in face_masks(L):
        core = m > 0.5
        ma, mb = float(a[core].mean()), float(b[core].mean())
        if face_ok(ma, mb):
            out.append((ma, mb))
    return out


def fix_faces(L, a, b, scene_skin=None):
    """Each face's skin moved into the real-skin band - to the skin colour of the faces around it in the same
    scene when there are good ones (so a person looks the same in every shot); its own tone and shading kept."""
    for m in face_masks(L):
        core = m > 0.5
        ma, mb = float(a[core].mean()), float(b[core].mean())
        if face_ok(ma, mb):
            continue
        ta, tb = scene_skin if scene_skin is not None and face_ok(*scene_skin) else skin_target(ma, mb)
        k = np.clip(np.hypot(ta, tb) / max(np.hypot(ma, mb), 1e-3), 0.6, 1.0)
        na, nb = ta + (a - ma) * k, tb + (b - mb) * k          # the face's own colour variation, scaled
        w = np.clip(m * 2.0, 0.0, 1.0)                         # the whole face, feathered at its edge
        a, b = a * (1 - w) + na * w, b * (1 - w) + nb * w
    return a, b


# ------------------------------------------------------------------ shading (light and colour together)
def shade_mask(L, a, b):
    """Colour too strong for its light: real colours fade in deep shadow (bright colours such as yellow are
    naturally light AND strong, so highlights are left alone)."""
    C = np.hypot(a, b)
    return (L < 20) & (C > shade_cap(L) + 6.0)


def shade_cap(L):
    return 6.0 + 74.0 * np.clip(L / 20.0, 0.0, 1.0)


def fix_shade(L, a, b):
    C = np.hypot(a, b)
    cap = shade_cap(L)
    k = np.where(C > cap, (cap + 0.3 * (C - cap)) / np.maximum(C, 1e-6), 1.0)
    return a * k, b * k


# ------------------------------------------------------------------ for colour_qc
def measure(L, a, b, idx=0):
    m = dict(red=float(red_mask(a, b).mean()), cast=float(red_mask(a, b, CAST_C, top=40.0).mean()),
             greenc=float(green_mask(a, b).mean()), patchy=float(patch_mask(L, a, b).mean()),
             shade=float(shade_mask(L, a, b).mean()), face=-1.0, skins=[])
    if idx % FACE_EVERY == 0:
        m["face"] = bad_faces(L, a, b)
        m["skins"] = good_faces(L, a, b)
    return m


def scene_skin(ms):
    """The median real skin colour of the faces in a scene's frames (None when there were none)."""
    s = [x for m in ms for x in (m.get("skins") or [])]
    if not s:
        return None
    a = np.median(np.array(s), axis=0)
    return float(a[0]), float(a[1])


def flags(m):
    out = set()
    if m.get("red", 0.0) > RED_SHARE or m.get("cast", 0.0) > CAST_SHARE:
        out.add("red")
    if m.get("greenc", 0.0) > GREEN_SHARE:
        out.add("greenc")
    if m.get("patchy", 0.0) > PATCH_SHARE:
        out.add("patchy")
    if m.get("face", -1.0) > 0.0005:
        out.add("face")
    if m.get("shade", 0.0) > 0.02:
        out.add("shade")
    return out


def fix(L, a, b, flags, skin=None):
    """All of the above that were found in this frame (colour only)."""
    if "face" in flags:
        a, b = fix_faces(L, a, b, skin)
    if "red" in flags:
        a, b = fix_red(a, b)
    if "greenc" in flags:
        a, b = fix_green(a, b)
    if "patchy" in flags:
        a, b = fix_patchy(L, a, b)
    if "shade" in flags:
        a, b = fix_shade(L, a, b)
    return a, b
