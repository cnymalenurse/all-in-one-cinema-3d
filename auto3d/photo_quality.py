# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔎 Is a web photo clear enough to learn colours from?

Claude Colorizer AI only learns from photos where the colours can be trusted. A photo is turned away when it is
  • blurred       - out of focus or shaken (too little fine detail, or detail in only one direction = motion blur),
  • too dark / too bright - most of it near black or near white, or large areas burnt out (no colour left there),
  • flat / hazy   - very little contrast (fog, haze, washed-out scans: the colours are greyed),
  • noisy         - heavy grain / sensor noise (the colour of each spot is unreliable),
  • blocky        - heavy JPEG compression (8×8 blocks smear and shift colours),
  • too small     - under MIN_SIDE pixels on the short side.
check(img) -> (True, "") or (False, reason). Works on a PIL image; fast (on a 512 px copy)."""
import numpy as np

MIN_SIDE = 400
SHARP_MIN = 0.5           # same scale as example_download.sharpness (in-focus photos about 1.2-6)
MOTION_RATIO = 3.2        # detail in one direction this many times more than across it = shaken
DARK, BRIGHT = 0.70, 0.70  # share of pixels near black / near white
CLIPPED = 0.45            # share of burnt-out (pure white) pixels
CONTRAST_MIN = 0.10       # spread of brightness (0..1)
NOISE_MAX = 0.010         # grain level in smooth areas (0..1)
BLOCK_MAX = 2.2           # how much stronger the 8×8 block edges are than other edges

REASONS = {"small": "too small", "blur": "blurred", "motion": "shaken (motion blur)", "dark": "too dark",
           "bright": "too bright", "clipped": "burnt-out areas", "flat": "flat / hazy", "noise": "too grainy",
           "blocky": "heavy JPEG blocks"}


def _gray(img):
    g = np.asarray(img.convert("L"), np.float32) / 255.0
    return g


def measures(img):
    """The numbers the decision is made on (also shown in tests)."""
    import cv2
    w, h = img.size
    small = img.convert("RGB")
    small.thumbnail((512, 512))
    g = _gray(small)
    # motion blur kills fine detail along the shake direction only: compare 2nd derivatives in x and y
    dxx = float(np.mean(np.abs(cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3))))
    dyy = float(np.mean(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3))))
    lap = cv2.Laplacian(g, cv2.CV_32F)
    sharp = float(lap.var() * 1000.0)
    # grain: Immerkær's noise estimate (a 3×3 mask that ignores smooth slopes), measured on the calmest half
    mk = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(g, -1, mk))[1:-1, 1:-1]
    calm = r <= np.percentile(r, 50)
    noise = float(np.sqrt(np.pi / 2) / 6 * r[calm].mean()) if calm.any() else 0.0
    # JPEG blocks on the full-size picture: differences across 8-pixel borders vs elsewhere
    fg = _gray(img) if max(w, h) <= 2048 else g
    dx = np.abs(np.diff(fg, axis=1))
    cols = np.arange(dx.shape[1])
    on = dx[:, (cols % 8) == 7].mean() if dx.shape[1] > 16 else 0.0
    off = dx[:, (cols % 8) != 7].mean() if dx.shape[1] > 16 else 1.0
    blocky = float(on / max(off, 1e-4))
    return {"short_side": min(w, h), "sharp": sharp, "motion": max(dxx, dyy) / max(min(dxx, dyy), 1e-4),
            "dark": float((g < 0.08).mean()), "bright": float((g > 0.92).mean()),
            "clipped": float((g > 0.985).mean()), "contrast": float(np.percentile(g, 95) - np.percentile(g, 5)) / 2,
            "noise": noise, "blocky": blocky}


def check(img):
    """-> (ok, reason key)."""
    try:
        m = measures(img)
    except Exception:       # noqa - unreadable: not clear enough
        return False, "blur"
    if m["short_side"] < MIN_SIDE:
        return False, "small"
    if m["sharp"] < SHARP_MIN:
        return False, "blur"
    if m["motion"] > MOTION_RATIO:
        return False, "motion"
    if m["dark"] > DARK:
        return False, "dark"
    if m["bright"] > BRIGHT:
        return False, "bright"
    if m["clipped"] > CLIPPED:
        return False, "clipped"
    if m["contrast"] < CONTRAST_MIN:
        return False, "flat"
    if m["noise"] > NOISE_MAX:
        return False, "noise"
    if m["blocky"] > BLOCK_MAX:
        return False, "blocky"
    return True, ""
