# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""💓 Colour pulsing - colours that keep going bright, dull, bright again while the film plays.

A colorizer colours every frame on its own, so the STRENGTH of the colour (how vivid it is) can swing up and down
a little from frame to frame. Each single step is small, so the ordinary flicker test (colour jumps between two
frames) misses it - but together the swings make objects throb.

How it is found (part of 🩺 Check & repair colours):
  • every frame is cut into a grid of 12 × 7 parts; for each part the colour strength and brightness are noted;
  • within each scene, the steady colour strength of each part is worked out over about one second (a running
    median, so the swings themselves don't count);
  • a stretch PULSES when the colour strength keeps crossing above and below that steady value - at least three
    times within a second - by more than a few percent. One real change (a light switched on, someone walking in)
    is never mistaken for pulsing, because it does not swing back and forth;
  • parts whose picture changes (movement) are trusted less, so moving things are not dulled or brightened.
How it is repaired: in the pulsing stretch, the colour strength of every part is set back to its steady value
(the colour itself - its hue - and the brightness and detail are never changed; grey stays grey).
Brightness that pulses is reported too (that is the film's own flicker: 🧽 Restore's deflicker fixes it)."""
import numpy as np

GW, GH = 12, 7                 # grid
CMIN = 5.0                     # parts with less colour than this are left alone (grey, near grey)
LSTAB = 12.0                   # brightness change (0-255) of a part at which it counts as "moving"
PULSE_RMS = 0.035              # typical swing of the whole picture's colour strength (3.5 %)
CELL_RMS, CELL_SHARE = 0.07, 0.10   # ... or of 10 % of the coloured parts (7 %)
CROSS = 3                      # crossings of the steady value within the window
L_RMS = 0.025                  # brightness pulsing (reported)
GMIN, GMAX = 0.65, 1.5         # the most the colour strength is changed
CHUNK = 1500                   # frames worked out at a time


def _cv2():
    import cv2
    return cv2


def cells(L, a, b):
    """-> (colour strength grid, brightness grid), GH × GW, float32."""
    cv2 = _cv2()
    C = np.hypot(a, b).astype(np.float32)
    return (cv2.resize(C, (GW, GH), interpolation=cv2.INTER_AREA),
            cv2.resize(L.astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA))


def _trend(x, r):
    """Steady value along time (axis 0): running median over 2r+1 frames, then a light smoothing."""
    T = x.shape[0]
    if T < 3:
        return x.copy()
    r = max(1, min(r, (T - 1) // 2))
    pad = np.concatenate([x[r:0:-1], x, x[-2:-r - 2:-1]], axis=0)
    med = np.empty_like(x)
    for s0 in range(0, T, CHUNK):                       # in pieces: an hour-long shot needs little memory
        s1 = min(T, s0 + CHUNK)
        win = np.lib.stride_tricks.sliding_window_view(pad[s0:s1 + 2 * r], 2 * r + 1, axis=0)
        med[s0:s1] = np.median(win, axis=-1)
    k = max(1, r // 3)
    p2 = np.concatenate([med[k:0:-1], med, med[-2:-k - 2:-1]], axis=0)
    return np.lib.stride_tricks.sliding_window_view(p2, 2 * k + 1, axis=0).mean(axis=-1)


def _rolling(x, r):
    """Rolling RMS and number of crossings of 0 (only swings bigger than 1 %) over 2r+1 frames (axis 0)."""
    T = x.shape[0]
    r = max(1, min(r, max(1, (T - 1) // 2)))
    s = np.sign(np.where(np.abs(x) > 0.01, x, 0.0))
    # carry the last sign over the tiny values, so a crossing is counted once
    for t in range(1, T):
        s[t] = np.where(s[t] == 0, s[t - 1], s[t])
    cr = (s[1:] * s[:-1] < 0).astype(np.float32)
    cr = np.concatenate([np.zeros_like(cr[:1]), cr], axis=0)
    def wsum(v):                                       # sum over 2r+1 frames (running totals: little memory)
        p = np.concatenate([v[r:0:-1], v, v[-2:-r - 2:-1]], axis=0).astype(np.float64)
        c = np.concatenate([np.zeros_like(p[:1]), np.cumsum(p, axis=0)], axis=0)
        return (c[2 * r + 1:] - c[:-2 * r - 1]).astype(np.float32)
    rms = np.sqrt(np.maximum(wsum(x * x), 0) / (2 * r + 1))
    crs = np.rint(wsum(cr))
    return rms, crs


def analyse(ms, scene, fps=24.0):
    """Per-frame measurements (with "pc" / "pl" grids) -> (pulsing frames, {frame: gain grid}, brightness frames)."""
    cv2 = _cv2()
    scene = np.asarray(scene)
    r = max(3, int(round(float(fps or 24.0) * 0.5)))          # about one second in all
    pulsing, gains, lpulse = set(), {}, set()
    for sid in np.unique(scene):
        idx = np.flatnonzero(scene == sid)
        if len(idx) < max(8, r):
            continue
        if any(ms[i].get("pc") is None for i in idx):
            continue
        C = np.stack([ms[i]["pc"] for i in idx]).astype(np.float32)        # T × GH × GW
        L = np.stack([ms[i]["pl"] for i in idx]).astype(np.float32)
        tC, tL = _trend(C, r), _trend(L, r)
        colour = tC > CMIN                                                   # coloured parts
        wsum = colour.sum(axis=(1, 2))
        c = np.where(wsum > 0, (C * colour).sum(axis=(1, 2)) / np.maximum(wsum, 1), 0.0)
        tc = np.where(wsum > 0, (tC * colour).sum(axis=(1, 2)) / np.maximum(wsum, 1), 0.0)
        ok = (wsum >= 3) & (tc > CMIN)
        rg = np.where(ok, c / np.maximum(tc, 1e-3) - 1.0, 0.0)
        steady = np.clip(1.0 - np.abs(L - tL) / LSTAB, 0.0, 1.0)            # moving parts count less
        rc = np.where(colour, (C / np.maximum(tC, 1e-3) - 1.0) * steady, 0.0)
        g_rms, g_cr = _rolling(rg, r)
        c_rms, c_cr = _rolling(rc, r)
        cell_hit = colour & (c_rms > CELL_RMS) & (c_cr >= CROSS)
        share = cell_hit.sum(axis=(1, 2)) / np.maximum(colour.sum(axis=(1, 2)), 1)
        active = ok & (((g_rms > PULSE_RMS) & (g_cr >= CROSS)) | (share >= CELL_SHARE))
        if active.any():                                                     # the whole stretch, a little wider
            k = max(1, r // 2)
            act = np.convolve(active.astype(np.float32), np.ones(2 * k + 1), "same") > 0
            for t in np.flatnonzero(act & ok):
                gg = float(np.clip(tc[t] / max(c[t], 1e-3), GMIN, GMAX))     # the whole picture
                left = C[t] * gg / np.maximum(tC[t], 1e-3)                   # what is left in each part
                gc = np.where(colour[t], 1.0 + (1.0 / np.maximum(left, 1e-3) - 1.0) * steady[t], 1.0)
                g = np.clip(gg * np.clip(gc, GMIN, GMAX), GMIN, GMAX).astype(np.float32)
                g = cv2.GaussianBlur(g, (3, 3), 0)
                if float(np.abs(g - 1.0).max()) > 0.01:
                    gains[int(idx[t])] = g.astype(np.float16)
                    pulsing.add(int(idx[t]))
        ml = L.mean(axis=(1, 2))                                             # 💡 brightness pulsing (reported)
        tl = _trend(ml, r)
        rl = np.where(tl > 8, ml / np.maximum(tl, 1e-3) - 1.0, 0.0)
        l_rms, l_cr = _rolling(rl, r)
        lpulse |= {int(i) for i in idx[(l_rms > L_RMS) & (l_cr >= CROSS)]}
    return pulsing, gains, lpulse


def apply(a, b, grid):
    """Set the colour strength back to its steady value (the hue stays, grey stays grey)."""
    cv2 = _cv2()
    h, w = a.shape
    g = cv2.resize(np.asarray(grid, np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    g = np.clip(g, GMIN, GMAX)
    return a * g, b * g


def area_ratio(a, b, wa, wb, use):
    """🖌 Editor: the highlighted area against the frame before (moved along the motion) -> (strength ratio,
    share of the change that is only strength, not hue)."""
    if use.sum() < 20:
        return 1.0, 0.0
    C, Cw = np.hypot(a[use], b[use]), np.hypot(wa[use], wb[use])
    ratio = float(np.median(Cw) / max(float(np.median(C)), 1e-3))
    total = float(np.hypot(a[use] - wa[use], b[use] - wb[use]).mean())
    mag = float(np.abs(C - Cw).mean())
    return ratio, (mag / total if total > 1e-6 else 0.0)
