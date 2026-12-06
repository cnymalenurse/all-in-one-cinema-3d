# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📍 Colour pins: click a spot in a frame, choose its colour - it keeps that colour through the shot and wherever it
appears again.

A pin = a point in one frame of the film (time + position), the colour you chose for it, and a small picture of the
area around it (so it can be found again). While colorizing, for every frame:
  • in the shot where you set it, and in every later or earlier shot where the pin's area is found again (matched by
    its shape and texture, ORB features + a picture check), the pin follows the thing it is on (optical flow);
  • the area the pin is on (similar brightness around the point, not further than the area you saw when you set it)
    gets your colour - only the colour; the brightness / detail of the picture is never changed. Its edge is soft.
Pins are kept per video in settings\\colour_pins\\<video>.json. They work with every colour model and both modes."""
import base64
import json
import os

import numpy as np

PATCH = 96               # the picture kept around a pin (pixels, at WORK_W)
WORK_W = 640             # tracking / matching width
TOL = 14                 # brightness tolerance of the pinned area (0..255)
MAX_AREA = 0.20          # a pinned area is never more than 20 % of the picture
CUT_DIFF = 28.0          # mean brightness change (64x36) that means a new shot
REFIND_EVERY = 6         # frames between tries to find a lost pin again within a shot
STRENGTH = 0.9


# ------------------------------------------------------------------ storage
def _key(video):
    b = os.path.basename(str(video or "")).lower()
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in b)[:120] or "video"


def pins_file(video):
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "colour_pins", _key(video) + ".json")


def load(video):
    try:
        with open(pins_file(video), encoding="utf-8") as f:
            d = json.load(f)
        return [p for p in d.get("pins", []) if isinstance(p, dict) and "rgb" in p]
    except Exception:       # noqa
        return []


def save(video, pins):
    p = pins_file(video)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"video": os.path.basename(str(video)), "pins": pins}, f)
    os.replace(p + ".tmp", p)


# ------------------------------------------------------------------ helpers
def _gray(rgb):
    import cv2
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    if w > WORK_W:
        g = cv2.resize(g, (WORK_W, max(2, int(round(h * WORK_W / w)))), interpolation=cv2.INTER_AREA)
    return g


def _region(g, x, y, max_r=None):
    """The pinned area around (x, y) in the work-size gray picture: connected, similar brightness. -> float mask"""
    import cv2
    h, w = g.shape
    x, y = int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))
    gb = cv2.GaussianBlur(g, (5, 5), 0)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(gb.copy(), mask, (x, y), 0, TOL, TOL, 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
                  | (255 << 8))
    m = mask[1:-1, 1:-1] > 0
    r = max_r if max_r else np.sqrt(MAX_AREA * h * w / np.pi)
    yy, xx = np.ogrid[:h, :w]
    m &= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    if m.sum() < 9:                           # a tiny spot: a small soft disc
        m = (xx - x) ** 2 + (yy - y) ** 2 <= 16
    f = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.5, w / 320))
    return np.clip(f * 1.4, 0, 1)


def _patch(g, x, y):
    h, w = g.shape
    r = PATCH // 2
    x0, y0 = int(min(max(x - r, 0), max(w - PATCH, 0))), int(min(max(y - r, 0), max(h - PATCH, 0)))
    return g[y0:y0 + PATCH, x0:x0 + PATCH].copy(), (x - x0, y - y0)


def make_pin(frame_rgb, t, x, y, rgb, name=""):
    """A new pin from the frame you clicked: x, y = 0..1 of the picture, rgb = the colour you chose."""
    g = _gray(frame_rgb)
    h, w = g.shape
    px, py = x * w, y * h
    m = _region(g, px, py)
    r = float(np.sqrt(max(m.sum(), 9) / np.pi)) * 1.6 / w         # how far the area may reach (part of the width)
    patch, (ox, oy) = _patch(g, px, py)
    return {"t": float(t), "x": float(x), "y": float(y), "rgb": [int(c) for c in rgb], "name": name,
            "reach": min(r, 0.5), "patch": base64.b64encode(patch.tobytes()).decode(), "pshape": list(patch.shape),
            "pofs": [float(ox), float(oy)]}


def _unpatch(p):
    try:
        a = np.frombuffer(base64.b64decode(p["patch"]), np.uint8).reshape(p["pshape"])
        return a, p.get("pofs", [a.shape[1] / 2, a.shape[0] / 2])
    except Exception:       # noqa
        return None, None


def _lab_of(rgb):
    import cv2
    return cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def paint(frame_rgb, x, y, rgb, reach, strength=STRENGTH):
    """Give the area at (x, y) (work-size coordinates) the colour rgb - only the colour, not the brightness."""
    import cv2
    H, W = frame_rgb.shape[:2]
    g = _gray(frame_rgb)
    h, w = g.shape
    m = _region(g, x, y, max_r=reach * w)
    if m.max() <= 0:
        return frame_rgb
    if (h, w) != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(m > 0.01)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    box = np.ascontiguousarray(frame_rgb[y0:y1, x0:x1])
    lab = cv2.cvtColor(box, cv2.COLOR_RGB2LAB).astype(np.float32)
    tgt = _lab_of(rgb)
    a = (m[y0:y1, x0:x1] * strength)[..., None]
    lab[..., 1:] = lab[..., 1:] * (1 - a) + tgt[1:] * a
    out = frame_rgb.copy()
    out[y0:y1, x0:x1] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out


def find(g, pin):
    """Where the pin's area is in this (work-size gray) picture, or None. ORB features, then a picture check."""
    import cv2
    patch, ofs = _unpatch(pin)
    if patch is None or patch.size == 0:
        return None
    best = None
    try:
        orb = cv2.ORB_create(400, edgeThreshold=8, patchSize=15)
        k1, d1 = orb.detectAndCompute(patch, None)
        k2, d2 = orb.detectAndCompute(g, None)
        if d1 is not None and d2 is not None and len(k1) >= 6 and len(k2) >= 6:
            ms = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
            good = [m[0] for m in ms if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) >= 6:
                a = np.float32([k1[m.queryIdx].pt for m in good])
                b = np.float32([k2[m.trainIdx].pt for m in good])
                M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=4)
                if M is not None and inl is not None and int(inl.sum()) >= 6:
                    s = float(np.hypot(M[0, 0], M[1, 0]))
                    if 0.5 <= s <= 2.0:
                        best = M @ np.array([ofs[0], ofs[1], 1.0])
    except Exception:       # noqa
        best = None
    if best is None:                          # little texture: the picture itself (3 sizes), very strict
        for s in (1.0, 0.8, 1.25):
            p = patch if s == 1.0 else cv2.resize(patch, None, fx=s, fy=s)
            if p.shape[0] >= g.shape[0] or p.shape[1] >= g.shape[1] or p.std() < 6:
                continue
            r = cv2.matchTemplate(g, p, cv2.TM_CCOEFF_NORMED)
            _, v, _, loc = cv2.minMaxLoc(r)
            if v >= 0.85:
                best = np.array([loc[0] + ofs[0] * s, loc[1] + ofs[1] * s])
                break
    if best is None:
        return None
    x, y = float(best[0]), float(best[1])
    h, w = g.shape
    return (x, y) if 0 <= x < w and 0 <= y < h else None


def _is_cut(a, b):
    """A new shot: the brightness changed a lot, or the picture's layout did (low correlation)."""
    if float(np.abs(a - b).mean()) > CUT_DIFF:
        return True
    a0, b0 = a - a.mean(), b - b.mean()
    den = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
    return den > 1e-3 and float((a0 * b0).sum()) / den < 0.5


# ------------------------------------------------------------------ while colorizing
class PinTracker:
    """apply(frames uint8 [n, H, W, 3], first frame number) -> frames with the pins' colours.
    fps / time_offset: film time of each frame; full=(W, H) and crop offset (left, top) when the bars are cut off."""

    def __init__(self, pins, fps, time_offset=0.0, full=None, crop_lt=(0, 0), log=print):
        self.pins = [dict(p) for p in pins]
        self.fps, self.t0 = float(fps or 24.0), float(time_offset or 0.0)
        self.full, self.lt = full, crop_lt
        self.log = log
        self.pos = [None] * len(self.pins)     # work-size position while the pin is on screen
        self.lost = [0] * len(self.pins)
        self.prev = self.prev_small = None
        self.used = 0

    def _start_pos(self, p, g, frame_wh):
        """The exact spot you clicked (in this frame's work-size coordinates)."""
        W, H = frame_wh
        fw, fh = self.full or (W, H)
        x = p["x"] * fw - self.lt[0]
        y = p["y"] * fh - self.lt[1]
        k = g.shape[1] / W
        return (x * k, y * k) if 0 <= x < W and 0 <= y < H else None

    def _track(self, g, pt):
        import cv2
        x, y = pt
        pts = np.float32([[x, y], [x - 6, y], [x + 6, y], [x, y - 6], [x, y + 6]]).reshape(-1, 1, 2)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, pts, None, winSize=(21, 21), maxLevel=3)
        if nxt is None:
            return None
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, nxt, None, winSize=(21, 21), maxLevel=3)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 2.0)
        if ok.sum() < 3:
            return None
        d = np.median((nxt - pts).reshape(-1, 2)[ok], axis=0)
        nx, ny = x + float(d[0]), y + float(d[1])
        h, w = g.shape
        return (nx, ny) if 0 <= nx < w and 0 <= ny < h else None

    def apply(self, frames, first):
        import cv2
        if not self.pins:
            return frames
        out = frames
        H, W = frames.shape[1:3]
        for i in range(frames.shape[0]):
            fr = frames[i]
            g = _gray(fr)
            small = cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            cut = self.prev is None or self.prev.shape != g.shape or _is_cut(small, self.prev_small)
            t = self.t0 + (first + i) / self.fps
            for k, p in enumerate(self.pins):
                if abs(t - p["t"]) <= 0.5 / self.fps:            # the frame you clicked: exactly there
                    self.pos[k] = self._start_pos(p, g, (W, H))
                elif cut:
                    self.pos[k] = find(g, p)
                    self.lost[k] = 0
                elif self.pos[k] is not None:
                    self.pos[k] = self._track(g, self.pos[k])
                else:
                    self.lost[k] += 1
                    if self.lost[k] % REFIND_EVERY == 0:
                        self.pos[k] = find(g, p)
                if self.pos[k] is not None:
                    if out is frames:
                        out = frames.copy()
                    x, y = self.pos[k]
                    out[i] = paint(out[i], x, y, p["rgb"], float(p.get("reach", 0.2)))
                    self.used += 1
            self.prev, self.prev_small = g, small
        return out


def tracker_for(settings, input_path, info, crop=None, log=print):
    """The PinTracker for this video (None when it has no pins)."""
    video = getattr(settings, "pins_video", "") or getattr(settings, "ref_video", "") or input_path
    pins = load(video)
    if not pins:
        return None
    lt = (crop[2], crop[0]) if crop and any(crop) else (0, 0)
    log(f"📍 {len(pins)} colour pin(s) for this video.")
    return PinTracker(pins, getattr(info, "fps", 24.0), getattr(settings, "time_offset", 0.0),
                      full=(info.width, info.height), crop_lt=lt, log=log)
