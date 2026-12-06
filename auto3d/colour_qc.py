# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺 Colour check & repair - after a black & white film is colorized, every frame is checked for colour defects
and the bad spots are repaired, so the whole film has one cohesive colour look. You see the results and decide.

What is looked for (on a small copy of every frame, in Lab colour - brightness and colour are separate):
  • colour FLICKER - colours jumping between frames of the same shot. The previous frame's colours are moved along
    with the motion (optical flow) first, so movement is never mistaken for flicker;
  • colour PULSING - colours that keep going bright, dull, bright again (colour_pulse.py: each part of the
    picture is followed for about a second; real changes that don't swing back and forth are left alone);
  • colour DRIFT - one frame's overall tint differs from the rest of its scene;
  • BLOTCHES - small stray patches of a colour that doesn't belong to their surroundings;
  • BLEEDING - colour spilling over object borders (colour edges where the picture has none);
  • GREEN HAZE - a weak, murky green over skin, clothing or walls (green_haze.py; strong real greens are fine);
  • UNCOLOURED AREAS - patches left grey: colour that dropped out since the previous frame, or part of a coloured
    surface left grey (no brightness edge between it and the colour around it - real grey things keep their own
    edge and stay grey);
  • TOO REDDISH / TOO GREENISH areas, PATCHY CLOTHING (suits, dresses: one even colour with its own shading),
    UNNATURAL FACES (each face's skin checked against real skin and matched to the same person's skin elsewhere in
    the scene) and COLOUR TOO STRONG FOR ITS LIGHT (glowing shadows) - colour_extra.py.
How it is repaired (only the frames where something was found; the BRIGHTNESS - all the picture's detail - is
never changed, only the colour):
  • flicker → the colour follows the previous repaired frame along the motion;
  • pulsing → the colour strength of every part is held at its steady value (the hue stays);
  • drift → the frame's tint is pulled to its scene's tint;
  • blotches → AI inpainting (LaMa, when installed - 🎬 Studio 3D's painter) fills them from their surroundings;
    without LaMa, OpenCV inpainting;
  • bleeding → edge-aware colour filter that snaps the colour back to the picture's edges;
  • uncoloured areas → the colour they had a moment ago (moved along the motion), the rest painted from the
    colour around them by the AI inpainting.
The repaired film is written next to the work files; nothing replaces the colorized film until you approve it."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WORK_W = 480                 # scan size
FLOW_W = 192                 # optical-flow size for the flicker test
CUT = 18.0                   # mean brightness change (0-255) that starts a new scene
FLICK_MIN, FLICK_X = 3.5, 2.5    # flicker: Lab units, and times the scene's typical change
DRIFT = 4.5                  # Lab units away from the scene's tint
BLOTCH_DEV, BLOTCH_C = 16.0, 14.0
BLOTCH_AREA = 0.0005         # share of the frame
BLEED = 0.02                 # share of pixels with colour edges where the picture has none
GREY_C, GREY_RING = 4.0, 12.0   # uncoloured: colour below this inside, above this around / a frame before
GREY_AREA = 0.001               # share of the frame
KINDS = {"flicker": "colour flicker", "pulse": "colour pulsing (bright / dull)", "drift": "colour drift", "blotch": "colour blotches",
         "bleed": "colour bleeding", "grey": "uncoloured areas", "green": "green haze",
         "red": "too reddish", "greenc": "too greenish", "patchy": "patchy clothing / surface colour",
         "face": "unnatural face colour", "shade": "colour too strong for its light"}
EXTRA = ("face", "red", "greenc", "patchy", "shade")          # colour_extra.py
WORKERS = max(1, min(12, (os.cpu_count() or 4) - 1))


def _cv2():
    import cv2
    return cv2


def lab(rgb):
    """uint8 RGB -> (L 0..255, a, b centred on 0) float32."""
    cv2 = _cv2()
    x = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return x[..., 0], x[..., 1] - 128.0, x[..., 2] - 128.0


def rgb_from(L, a, b):
    cv2 = _cv2()
    x = np.stack([L, a + 128.0, b + 128.0], -1)
    return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _flow(prev_L, cur_L):
    """(backward cur->prev, forward prev->cur) flows at FLOW_W, scaled back to the frame size."""
    cv2 = _cv2()
    h, w = cur_L.shape
    s = min(1.0, FLOW_W / max(w, 1))
    a = cv2.resize(prev_L.astype(np.uint8), (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur_L.astype(np.uint8), a.shape[::-1], interpolation=cv2.INTER_AREA)
    if not hasattr(_TL, "dis"):
        _TL.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    out = []
    for x, y in ((b, a), (a, b)):
        f = _TL.dis.calc(x, y, None)
        out.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) / s)
    return out


_TL = threading.local()


def _remap(img, fl):
    cv2 = _cv2()
    h, w = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def carried(prev_L, prev_a, prev_b, L):
    """The previous frame's colour moved along the motion to where things are now -> (a, b, reliable 0/1)."""
    back, fwd = _flow(prev_L, L)
    wa, wb, wL = _remap(prev_a, back), _remap(prev_b, back), _remap(prev_L, back)
    fa = np.stack([_remap(fwd[..., 0], back), _remap(fwd[..., 1], back)], -1)
    loop = np.hypot(back[..., 0] + fa[..., 0], back[..., 1] + fa[..., 1])
    ok = (loop < 1.0) & (np.abs(wL - L) < 6.0)
    return wa, wb, ok


def blotch_mask(L, a, b):
    """Small patches of colour that don't belong to their surroundings -> bool mask."""
    cv2 = _cv2()
    au = np.clip(a + 128, 0, 255).astype(np.uint8)
    bu = np.clip(b + 128, 0, 255).astype(np.uint8)
    h, w = L.shape
    # the surroundings' colour, measured at half size (4x faster, same result - it is a wide, smooth average)
    hs, ws = max(8, h // 2), max(8, w // 2)
    k = min(61, max(9, (min(hs, ws) // 5) | 1))          # wider than a blotch, so its inside counts too
    ma = cv2.resize(cv2.medianBlur(cv2.resize(au, (ws, hs), interpolation=cv2.INTER_AREA), k), (w, h),
                    interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128
    mb = cv2.resize(cv2.medianBlur(cv2.resize(bu, (ws, hs), interpolation=cv2.INTER_AREA), k), (w, h),
                    interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128
    dev = np.hypot(a - ma, b - mb)
    m = (dev > BLOTCH_DEV) & (np.hypot(a, b) > BLOTCH_C)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = L.size
    keep = np.zeros(n, bool)
    gl = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(L, cv2.CV_32F, 0, 1))
    ring_k = np.ones((5, 5), np.uint8)
    for i in range(1, n):
        if not 0.0008 * area <= st[i, cv2.CC_STAT_AREA] <= 0.03 * area:      # (specks = chroma subsampling)
            continue
        x, y, w, h = (int(v) for v in st[i, :4])
        x0, y0, x1, y1 = max(0, x - 3), max(0, y - 3), min(L.shape[1], x + w + 3), min(L.shape[0], y + h + 3)
        comp = (lab_[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        if not ring.any():
            continue
        # a blotch's colour differs from ALL around it (an object's corner shares the colour of the object)
        ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        ia, ib = float(np.median(ca[comp > 0])), float(np.median(cb[comp > 0]))
        same = float((np.hypot(ca[ring] - ia, cb[ring] - ib) < BLOTCH_DEV / 2).mean())
        # ... and a real object has a brightness edge around its colour; a blotch is colour without one
        if same < 0.25 and float((gl[y0:y1, x0:x1][ring] > 60).mean()) < 0.35:
            keep[i] = True
    return keep[lab_]


def grey_mask(L, a, b, wa=None, wb=None, ok=None):
    """Areas left without colour (grey) that should have it -> bool mask:
    • colour dropped out: the previous frame had colour there (moved along the motion), this frame is grey;
    • part of a coloured surface left grey: no brightness edge between the grey patch and the colour around it.
    Truly grey things (a grey suit, concrete) have their own brightness edge and stay grey."""
    cv2 = _cv2()
    C = np.hypot(a, b)
    grey = (C < GREY_C).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = np.zeros(L.shape, bool)
    if wa is not None and ok is not None:          # colour dropped out since the previous frame
        out |= (grey > 0) & ok & (np.hypot(wa, wb) > GREY_RING)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(grey, connectivity=8)
    area = L.size
    gl = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(L, cv2.CV_32F, 0, 1))
    k = np.ones((7, 7), np.uint8)
    for i in range(1, n):
        if not GREY_AREA * area <= st[i, cv2.CC_STAT_AREA] <= 0.15 * area:
            continue
        x, y, w, h = (int(v) for v in st[i, :4])
        x0, y0, x1, y1 = max(0, x - 4), max(0, y - 4), min(L.shape[1], x + w + 4), min(L.shape[0], y + h + 4)
        comp = (lab_[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, k) > 0) & (comp == 0)
        if not ring.any():
            continue
        coloured_around = float((C[y0:y1, x0:x1][ring] > GREY_RING).mean())
        edge = float((gl[y0:y1, x0:x1][ring] > 60).mean())
        if coloured_around > 0.7 and edge < 0.3:
            out[y0:y1, x0:x1] |= comp > 0
    m = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return m if m.mean() >= GREY_AREA else np.zeros_like(m)


def bleed_share(L, a, b):
    cv2 = _cv2()
    gl = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(L, cv2.CV_32F, 0, 1))
    gc = (np.abs(cv2.Sobel(a, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(a, cv2.CV_32F, 0, 1)) +
          np.abs(cv2.Sobel(b, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(b, cv2.CV_32F, 0, 1)))
    return float(((gc > 40) & (gl < 12)).mean())


def _one_thread():
    """Each worker uses one OpenCV thread - the workers already fill the cores (no fighting over them)."""
    if not getattr(_TL, "one", False):
        try:
            _cv2().setNumThreads(1)
        except Exception:       # noqa
            pass
        _TL.one = True


def measure(prev, cur, idx=0):
    """prev/cur: small uint8 RGB frames (prev None at a start) -> per-frame measurements."""
    _one_thread()
    L, a, b = lab(cur)
    sm = _cv2().resize(L, (64, 36), interpolation=_cv2().INTER_AREA)
    m = dict(small=sm)
    chroma = np.hypot(a, b) > 4
    m["tint"] = (float(a[chroma].mean()), float(b[chroma].mean())) if chroma.mean() > 0.02 else (0.0, 0.0)
    m["blotch"] = float(blotch_mask(L, a, b).mean())
    m["bleed"] = bleed_share(L, a, b)
    m["flick"] = 0.0
    wa = wb = ok = None
    if prev is not None:
        pL, pa, pb = lab(prev)
        psm = _cv2().resize(pL, (64, 36), interpolation=_cv2().INTER_AREA)
        m["cut"] = float(np.abs(sm - psm).mean()) > CUT
        if not m["cut"]:
            wa, wb, ok = carried(pL, pa, pb, L)
            use = ok & ((np.hypot(a, b) > 6) | (np.hypot(wa, wb) > 6))
            if use.mean() > 0.02:
                m["flick"] = float(np.hypot(a - wa, b - wb)[use].mean())
    else:
        m["cut"] = True
    m["grey"] = float(grey_mask(L, a, b, wa, wb, ok).mean())
    try:
        from . import colour_pulse
        m["pc"], m["pl"] = colour_pulse.cells(L, a, b)
    except Exception:       # noqa  (never stops the other checks)
        pass
    from .green_haze import share as green_share
    m["green"] = green_share(a, b, L)
    try:
        from . import colour_extra
        m.update(colour_extra.measure(L, a, b, idx))
    except Exception:       # noqa  (the extra checks never stop the main ones)
        pass
    return m


def flags_from(ms, fps=24.0):
    """Per-frame measurements -> per-frame defect flags, using each scene's own typical values."""
    n = len(ms)
    scene = np.zeros(n, int)
    s = 0
    for i, m in enumerate(ms):
        if i and m["cut"]:
            s += 1
        scene[i] = s
    flags = [set() for _ in range(n)]
    tints = {}
    from . import colour_extra as CX
    skins = {}
    for sid in range(s + 1):
        idx = np.flatnonzero(scene == sid)
        fl = np.array([ms[i]["flick"] for i in idx])
        typ = float(np.median(fl[fl > 0])) if (fl > 0).any() else 0.0
        tint = np.median(np.array([ms[i]["tint"] for i in idx]), axis=0)
        tints[sid] = (float(tint[0]), float(tint[1]))
        skins[sid] = CX.scene_skin([ms[i] for i in idx])
        face_until = -1
        for i in idx:
            m = ms[i]
            if m["flick"] > max(FLICK_MIN, FLICK_X * typ):
                flags[i].add("flicker")
            if len(idx) >= 6 and np.hypot(m["tint"][0] - tint[0], m["tint"][1] - tint[1]) > DRIFT:
                flags[i].add("drift")
            if m["blotch"] > BLOTCH_AREA:
                flags[i].add("blotch")
            if m["bleed"] > BLEED:
                flags[i].add("bleed")
            if m.get("grey", 0.0) >= GREY_AREA:
                flags[i].add("grey")
            from .green_haze import HAZE_SHARE
            if m.get("green", 0.0) >= HAZE_SHARE:
                flags[i].add("green")
            fx = CX.flags(m)
            if "face" in fx:                              # (faces are looked at on every 4th frame)
                face_until = i + CX.FACE_EVERY - 1
            elif m.get("face", -1.0) == 0.0:
                face_until = -1
            if i <= face_until:
                fx.add("face")
            flags[i] |= fx
    flags_from.skins = skins
    flags_from.pulse, flags_from.lpulse = {}, set()
    try:                                                  # 💓 colours going bright / dull / bright
        from . import colour_pulse
        pul, gains, lp = colour_pulse.analyse(ms, scene, fps)
        for i in pul:
            flags[i].add("pulse")
        flags_from.pulse, flags_from.lpulse = gains, lp
    except Exception:       # noqa
        pass
    return scene, tints, flags


def events(flags, fps):
    """Flagged frames -> list of (start s, end s, kind, frames) - consecutive frames of one kind together."""
    out = []
    for kind in KINDS:
        run = None
        for i, f in enumerate(list(flags) + [set()]):
            if kind in f:
                run = [i, i] if run is None else [run[0], i]
            elif run is not None:
                out.append((run[0] / fps, (run[1] + 1) / fps, kind, run[1] - run[0] + 1))
                run = None
    return sorted(out)


# ------------------------------------------------------------------ 1. scan
def scan(path, log=print, progress=None, stop=None, reader=None):
    """Check every frame -> report dict (scene, tint, flags per frame; events)."""
    from . import ffmpeg_io as fio
    info = fio.probe(path)
    w = min(WORK_W, info.width)
    h = max(16, int(round(info.height * w / info.width)))
    h -= h % 2
    rd = reader or fio.FrameReader(info, 0, None, size=(w, h))
    ms, prev, n = [], None, max(info.frames, 1)
    pool = ThreadPoolExecutor(WORKERS)
    log(f"🩺 Checking the colours of {info.frames} frames ({WORKERS} processor cores side by side)…")
    try:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            batch = rd.read(48)
            if batch is None:
                break
            pairs = [(prev if k == 0 else batch[k - 1], batch[k]) for k in range(len(batch))]
            base = len(ms)
            ms += list(pool.map(lambda kp: measure(*kp[1], idx=base + kp[0]), enumerate(pairs)))
            prev = batch[-1]
            if progress:
                progress(stage="🩺 Checking the colours", fraction=min(1.0, len(ms) / n))
    finally:
        pool.shutdown(wait=False)
        try:
            rd.close()
        except Exception:       # noqa
            pass
    scene, tints, flags = flags_from(ms, float(info.fps))
    ev = events(flags, float(info.fps))
    bad = sum(1 for f in flags if f)
    counts = {k: sum(1 for f in flags if k in f) for k in KINDS}
    log(f"🩺 {bad} of {len(flags)} frames need a colour repair: " +
        ", ".join(f"{KINDS[k]} {v}" for k, v in counts.items() if v) if bad else
        f"🩺 ✓ No colour defects found in {len(flags)} frames - the colours are cohesive.")
    lp = getattr(flags_from, "lpulse", set())
    if len(lp) > max(12, 0.02 * len(flags)):
        log(f"💡 The BRIGHTNESS pulses in {len(lp)} frames - that is the film's own flicker (not the colour). "
            "🧽 Restore with Deflicker turned up fixes it.")
    return dict(pulse=getattr(flags_from, "pulse", {}), lpulse=len(lp), path=path, frames=len(flags), scene=scene, tints=tints, flags=flags, events=ev, counts=counts,
                bad=bad, size=(w, h), fps=float(info.fps), skins=getattr(flags_from, "skins", {}))


# ------------------------------------------------------------------ 2. repair
def _guided_ab(L, a, b, r=4, eps=60.0):
    """Edge-aware colour: a, b follow the edges of the brightness picture (guided filter, guide = L)."""
    cv2 = _cv2()
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1))      # noqa: E731
    mI = box(L)
    vI = box(L * L) - mI * mI
    out = []
    for p in (a, b):
        mp = box(p)
        cov = box(L * p) - mI * mp
        A = cov / (vI + eps)
        B = mp - A * mI
        out.append(box(A) * L + box(B))
    return out


def _inpaint_ab(rgb, L, a, b, mask, painter=None):
    """Blotches: fill the COLOUR from the surroundings (brightness kept). LaMa if available, else OpenCV."""
    cv2 = _cv2()
    if painter is not None:
        try:
            import torch
            v = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            mk = torch.from_numpy(mask[None, None].copy())
            res = painter.paint(v, mk)[0].permute(1, 2, 0).cpu().numpy()
            _, pa, pb = lab(np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8))
            return np.where(mask, pa, a), np.where(mask, pb, b)
        except Exception:       # noqa  - OpenCV below
            pass
    m8 = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    out = []
    for p in (a, b):
        u = np.clip(p + 128, 0, 255).astype(np.uint8)
        f = cv2.inpaint(u, m8, 5, cv2.INPAINT_TELEA).astype(np.float32) - 128
        out.append(np.where(m8 > 0, f, p))
    return out


def fix_frame(rgb, flags, scene_tint, prev=None, painter=None, skin=None, pulse=None):
    """One full-size frame -> repaired frame. prev = (L, a, b) of the previous REPAIRED frame in the same scene;
    skin = the scene's real skin colour (for the faces); pulse = the frame's colour strength grid (💓)."""
    L, a, b = lab(rgb)
    if "pulse" in flags and pulse is not None:            # 💓 steady colour strength (first: the rest builds on it)
        from . import colour_pulse
        a, b = colour_pulse.apply(a, b, pulse)
    if flags & set(EXTRA):                                # 🙂 faces, too red / green, patchy clothing, shading
        from . import colour_extra
        a, b = colour_extra.fix(L, a, b, flags, skin)
    if "green" in flags:                                  # 🟢 murky green haze on skin / clothing / walls
        from .green_haze import fix as green_fix
        a, b = green_fix(a, b)
    if "drift" in flags:
        chroma = np.hypot(a, b) > 4
        if chroma.mean() > 0.02:
            da, db = scene_tint[0] - a[chroma].mean(), scene_tint[1] - b[chroma].mean()
            w = np.clip(np.hypot(a, b) / 12.0, 0, 1)            # grey stays grey
            a, b = a + da * w, b + db * w
    if "blotch" in flags:
        cv2 = _cv2()
        h, wd = L.shape
        s = min(1.0, WORK_W / wd)
        sm = (lambda x: cv2.resize(x, (int(wd * s), int(h * s)), interpolation=cv2.INTER_AREA)) if s < 1 else (lambda x: x)
        m = blotch_mask(sm(L), sm(a), sm(b))
        if s < 1:
            m = cv2.resize(m.astype(np.uint8), (wd, h), interpolation=cv2.INTER_NEAREST) > 0
        if m.any():
            a, b = _inpaint_ab(rgb, L, a, b, m, painter)
    if "grey" in flags:                                  # uncoloured areas get their proper colour
        cv2 = _cv2()
        h, wd = L.shape
        s_ = min(1.0, WORK_W / wd)
        sm = (lambda x: cv2.resize(x, (int(wd * s_), int(h * s_)), interpolation=cv2.INTER_AREA)) if s_ < 1 \
            else (lambda x: x)
        wa = wb = ok = None
        if prev is not None:
            pL, pa, pb = prev
            wa, wb, ok = carried(pL, pa, pb, L)
        g = grey_mask(sm(L), sm(a), sm(b), *((sm(wa), sm(wb), sm(ok.astype(np.float32)) > 0.5)
                                             if ok is not None else (None, None, None)))
        if s_ < 1:
            g = cv2.resize(g.astype(np.uint8), (wd, h), interpolation=cv2.INTER_NEAREST) > 0
        if g.any():
            if ok is not None:                           # the colour it had a moment ago, moved along the motion
                use = g & ok & (np.hypot(wa, wb) > GREY_RING)
                a, b = np.where(use, wa, a), np.where(use, wb, b)
                g = g & ~use
            if g.any():                                  # the rest: painted from the colour around it
                a, b = _inpaint_ab(rgb_from(L, a, b), L, a, b, g, painter)
    if "bleed" in flags:
        ga, gb = _guided_ab(L, a, b)
        a, b = ga, gb
    if "flicker" in flags and prev is not None:
        pL, pa, pb = prev
        wa, wb, ok = carried(pL, pa, pb, L)
        k = ok.astype(np.float32) * 0.7
        a, b = a * (1 - k) + wa * k, b * (1 - k) + wb * k
    return rgb_from(L, a, b), (L, a, b)


def repair(path, report, out_path, log=print, progress=None, stop=None, painter=None, encoder=None):
    """Write the repaired film to out_path (picture repaired, sound / subtitles copied from the colorized film)."""
    from . import ffmpeg_io as fio
    info = fio.probe(path)
    flags, scene, tints = report["flags"], report["scene"], report["tints"]
    skins = report.get("skins") or {}
    pulses = report.get("pulse") or {}
    W, H = info.width - info.width % 2, info.height - info.height % 2
    bitrate = max(4_000_000, int(os.path.getsize(path) * 8 / max(info.duration, 1) * 1.1))
    if encoder is None:                       # ⚡ the graphics card's own encoder (NVENC / AMF / QSV) when there is one
        try:
            from . import hardware
            hw_enc = hardware.detect().encoders
        except Exception:       # noqa
            hw_enc = ()
        encoder = fio.pick_encoder("auto", W, hw_enc)
    tmp_video = os.path.splitext(out_path)[0] + ".video" + os.path.splitext(out_path)[1]
    rd = fio.FrameReader(info, 0, None, size=(W, H))
    wr = fio.AsyncWriter(tmp_video, W, H, info.fps_str, encoder, bitrate)       # encodes while we repair
    pool = ThreadPoolExecutor(WORKERS)
    i, prev, n = 0, None, max(len(flags), 1)
    fixed = 0
    NEEDS_PREV = {"flicker", "grey"}

    def fix_alone(args):
        fr, f, tint, sk, pg = args
        _one_thread()
        return fix_frame(fr, f, tint, None, painter, sk, pg)

    try:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            batch = rd.read(24)
            if batch is None:
                break
            k0 = i
            fl = [flags[k0 + j] if k0 + j < len(flags) else set() for j in range(len(batch))]
            sid = [int(scene[k0 + j]) if k0 + j < len(scene) else -1 for j in range(len(batch))]
            # frames that don't need the previous frame are repaired side by side on all cores but one
            alone = [j for j in range(len(batch)) if fl[j] and not (fl[j] & NEEDS_PREV)]
            done = dict(zip(alone, pool.map(fix_alone, [(batch[j], fl[j], tints.get(sid[j], (0.0, 0.0)),
                                                         skins.get(sid[j]), pulses.get(k0 + j)) for j in alone])))
            out = []
            for j, fr in enumerate(batch):
                gi = k0 + j
                if gi and gi < len(scene) and scene[gi] != scene[gi - 1]:
                    prev = None
                if j in done:
                    rep, prev = done[j]
                    out.append(rep)
                    fixed += 1
                elif fl[j]:                     # flicker / colour dropout: follow the previous repaired frame
                    rep, prev = fix_frame(fr, fl[j], tints.get(sid[j], (0.0, 0.0)), prev, painter, skins.get(sid[j]),
                                         pulses.get(gi))
                    out.append(rep)
                    fixed += 1
                else:
                    out.append(fr)
                    nxt = flags[gi + 1] if gi + 1 < len(flags) else set()
                    prev = lab(fr) if (nxt & NEEDS_PREV) else None
            i += len(batch)
            wr.write(np.stack(out))
            if progress:
                progress(stage="🩺 Repairing the colours", fraction=min(1.0, i / n))
        wr.close()
    except BaseException:
        try:
            wr.abort()
        except Exception:       # noqa
            pass
        raise
    finally:
        pool.shutdown(wait=False)
        try:
            rd.close()
        except Exception:       # noqa
            pass
    # sound, subtitles and chapters from the colorized film
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", tmp_video, "-i", path, "-map", "0:v:0", "-map", "1:a?",
                 "-map", "1:s?", "-map_chapters", "1", "-c", "copy", out_path])
    try:
        os.remove(tmp_video)
    except OSError:
        pass
    if r.returncode != 0:
        raise RuntimeError("Could not finish the repaired file: " + (r.stderr or "")[-300:])
    log(f"🩺 {fixed} frames repaired - the brightness and detail are untouched, only colours were corrected.")
    return out_path
