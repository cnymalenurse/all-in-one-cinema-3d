# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎬 Studio 3D - the three stages a professional 2D->3D conversion studio uses, done automatically on every frame.

Studios (e.g. with YUVsoft's 2D-to-3D / Stereo Processing tools) convert a film in three stages. The program now
does all three by itself, checks its own work while it converts and corrects what it finds:

1. ROTOSCOPING / SEGMENTATION - every frame is cut into objects. Object borders are where the depth jumps (a
   person in front of a wall), plus, when the optional segmentation model is installed, where the AI sees that one
   kind of thing ends and another begins (person / sky / ground / building ...). Tiny bits and the border pixels
   themselves are given to the object whose depth they match (fg pixels stay with the fg - clean "roto" edges).

2. DEPTH CREATION PER OBJECT - inside each object the depth is cleaned without blurring across its border
   (edge-aware smoothing inside the mask), its shape is kept (a plane is fitted, the object's own relief is kept
   and, for things in front, strengthened so people aren't flat "cardboard cut-outs"); the sky is put at the far
   end, the ground becomes a smooth surface, and people / the main subject are separated a little from the
   background (more for Cinema, most for Pop-Out). The depth then FOLLOWS MOTION from frame to frame (optical flow,
   like YUVsoft's depth propagation) so objects don't "breathe" or flicker, and depth REFINEMENT snaps the depth
   edges to the picture's real edges (edge-aware upscaling to the full depth size).

3. PAINTING / CLEAN-UP - when the left and right eye views are made, the strips that become visible beside an
   object (occlusions) are filled with the REAL background whenever it was seen in an earlier frame of the shot
   (a "clean plate" built while the camera holds still), otherwise with mirrored background texture.

Checks and corrections along the way (the "director"):
   - how much of each eye had to be invented -> the 3D strength of that scene is eased just enough;
   - depth flicker -> the motion-following gets stronger;
   - depth edges that miss the picture's edges -> stronger edge refinement;
   - a block that was still clearly off after this is converted once more with the learned corrections.
Shot-by-shot stereography (as compositors do it by hand in Nuke, DaVinci Resolve or After Effects):
   - every shot gets its own depth grade and screen plane (convergence) from its content;
   - DEPTH BRIDGE across cuts: when the next shot's screen plane / depth is very different, it is eased in over
     about half a second so the viewer's eyes never have to jump (a stereographer's "convergence pull");
   - floating windows keep things in front of the screen from being cut by the frame edge.
Everything runs with what the program already has; the segmentation model is optional (download_models.bat)."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WORK = 320                 # working width for the object analysis (fast, and plenty for object shapes)
EDGE_MIN = 0.04            # depth jump (0..1, 2 px apart) that is always an object border
MIN_AREA = 0.002           # objects smaller than this share of the frame are merged into a neighbour
MAX_OBJECTS = 48
WORKERS = max(1, min(12, int(os.environ.get("CINEMA3D_CPU_THREADS", 0) or (os.cpu_count() or 4) - 1)))
STILL = 0.012              # median brightness change (0..1) below which the camera counts as holding still
PLATE_GAP = 0.04           # the clean plate must be this much further away than what is in front now

# the three 3D settings, improved: how strongly people / the subject separate from the background, how much
# shape objects keep, and how much invented picture per eye each setting accepts before easing the depth
STUDIO = {
    "normal": dict(subject_pop=0.03, relief=1.05, hole_target=0.010),
    "cinema": dict(subject_pop=0.07, relief=1.15, hole_target=0.016),
    "popout": dict(subject_pop=0.12, relief=1.25, hole_target=0.024),
}
SKY, GROUND, PERSON = 1, {3, 4, 5, 6}, 9          # seg.GROUPS ids: sky; grass/water/ground/road; person


def _cv2():
    import cv2
    return cv2


def _box(a, r):
    return _cv2().blur(a, (2 * r + 1, 2 * r + 1), borderType=_cv2().BORDER_REPLICATE)


def _plate_camera_still(previous, current):
    a = np.ascontiguousarray(previous[0].float().mean(dim=0).cpu().numpy())
    b = np.ascontiguousarray(current[0].float().mean(dim=0).cpu().numpy())
    (dx, dy), confidence = _cv2().phaseCorrelate(a, b)
    return bool(np.isfinite(dx) and np.isfinite(dy) and np.isfinite(confidence)
                and confidence >= 0.1 and np.hypot(dx, dy) <= 0.5)


def _jump(d):
    """How much the depth jumps around each pixel (2 px apart, horizontal and vertical)."""
    j = np.zeros_like(d)
    j[:, 1:-1] = np.abs(d[:, 2:] - d[:, :-2])
    j[1:-1, :] = np.maximum(j[1:-1, :], np.abs(d[2:, :] - d[:-2, :]))
    return j


def _means(labels, d, n):
    cnt = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
    s = np.bincount(labels.ravel(), weights=d.ravel(), minlength=n)
    return s / np.maximum(cnt, 1), cnt


# ------------------------------------------------------------------ stage 1: rotoscoping / segmentation
def roto(d, groups=None):
    """d (h,w) depth 0..1 (1 = near), groups (h,w) seg group ids or None -> (labels (h,w) int32 0..n-1, n).
    Objects are the areas enclosed by depth jumps (and by changes of the kind of thing)."""
    cv2 = _cv2()
    h, w = d.shape
    j = _jump(d)
    thr = max(EDGE_MIN, 4.0 * float(np.median(j)))
    edge = j > thr
    if groups is not None:
        g = groups
        gb = np.zeros_like(edge)
        gb[:, 1:] |= g[:, 1:] != g[:, :-1]
        gb[1:, :] |= g[1:, :] != g[:-1, :]
        edge |= gb
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # close 1-px gaps (no leaks)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~edge).astype(np.uint8), connectivity=4)
    lab = lab.astype(np.int32)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    area[0] = 0                                                                   # 0 = border pixels
    order = np.argsort(-area)
    keep = [int(i) for i in order if area[i] >= MIN_AREA * h * w][:MAX_OBJECTS]
    if not keep:
        return np.zeros((h, w), np.int32), 1
    remap = np.full(n, -1, np.int32)
    remap[keep] = np.arange(len(keep), dtype=np.int32)
    lab = remap[lab]
    k = len(keep)
    means, _ = _means(np.where(lab >= 0, lab, k), d, k + 1)
    # border pixels / tiny bits join the neighbouring object whose depth they match best
    for _ in range(3):                              # the thin borders: by depth (fg stays with the fg)
        un = lab < 0
        if not un.any():
            break
        best, bestd = lab.copy(), np.full(d.shape, np.inf, np.float32)
        pad = np.pad(lab, 1, constant_values=-1)
        for nb in (pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]):   # the 4 neighbours
            ok = un & (nb >= 0)
            diff = np.where(ok, np.abs(d - means[np.maximum(nb, 0)]), np.inf)
            better = diff < bestd
            best = np.where(better, nb, best)
            bestd = np.where(better, diff, bestd)
        lab = np.where(un & (best >= 0), best, lab)
    un = lab < 0
    if un.any():                                    # the rest (tiny bits): the nearest object
        _, near = cv2.distanceTransformWithLabels(un.astype(np.uint8), cv2.DIST_L2, 3,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        src = np.zeros(int(near.max()) + 1, np.int32)
        ok = ~un
        src[near[ok]] = lab[ok]
        lab = np.where(un, src[near], lab)
    return lab, k


def _kind_box(m, d, gray, groups, area, h, w, y_off, q12):
    """'sky' | 'ground' | 'person' | 'thing' for one object mask (inside its box; y_off = box top)."""
    if groups is not None:
        g = np.bincount(groups[m].ravel().astype(np.int64), minlength=16)
        top = int(np.argmax(g))
        share = g[top] / max(g.sum(), 1)
        if top == SKY and share > 0.5:
            return "sky"
        if top == PERSON and share > 0.4:
            return "person"
        if top in GROUND and share > 0.5:
            return "ground"
        return "thing"
    ys = np.nonzero(m)[0] + y_off
    if area > 0.03 and ys.min() == 0 and np.mean(ys < h * 0.35) > 0.6 and float(np.std(gray[m])) < 0.045 \
            and float(np.median(d[m])) <= q12 + 0.02:
        return "sky"
    if area > 0.05 and ys.max() >= h - 1 and np.mean(ys > h * 0.55) > 0.6:
        return "ground"
    return "thing"


# ------------------------------------------------------------------ stage 2: depth per object
def _bboxes(labels, n):
    """(n,4) y0,y1,x0,x1 (exclusive) of every object, in one pass."""
    h, w = labels.shape
    rows = np.zeros((n, h), bool)
    cols = np.zeros((n, w), bool)
    rows[labels, np.arange(h)[:, None]] = True
    cols[labels, np.arange(w)[None, :]] = True
    bb = np.empty((n, 4), np.int64)
    bb[:, 0] = np.argmax(rows, 1)
    bb[:, 1] = h - np.argmax(rows[:, ::-1], 1)
    bb[:, 2] = np.argmax(cols, 1)
    bb[:, 3] = w - np.argmax(cols[:, ::-1], 1)
    empty = ~rows.any(1)
    bb[empty] = 0
    return bb


def object_depth(d, gray, labels, n, groups, studio):
    """Clean, shaped depth per object (each object is worked on inside its own box - fast).
    Returns (depth (h,w), kinds list)."""
    h, w = d.shape
    out = d.copy()
    q12 = float(np.quantile(d, 0.12))
    kinds, subject, near = [], None, -1.0
    sky = np.zeros_like(d, bool)
    pops = np.zeros_like(d)
    bbs = _bboxes(labels, n)
    for i in range(n):
        y0, y1, x0, x1 = (int(v) for v in bbs[i])
        if y1 <= y0 or x1 <= x0:
            kinds.append("thing")
            continue
        p0, p1, q0, q1 = max(0, y0 - 2), min(h, y1 + 2), max(0, x0 - 2), min(w, x1 + 2)   # box + blur margin
        lb, db = labels[p0:p1, q0:q1], d[p0:p1, q0:q1]
        m = lb == i
        cnt = int(m.sum())
        if cnt < 8:
            kinds.append("thing")
            continue
        area = cnt / float(h * w)
        kind = _kind_box(m, db, gray[p0:p1, q0:q1], None if groups is None else groups[p0:p1, q0:q1],
                         area, h, w, p0, q12)
        kinds.append(kind)
        if kind == "sky":
            sky[p0:p1, q0:q1] |= m
            continue
        mf = m.astype(np.float32)
        sm = _box(db * mf, 2) / np.maximum(_box(mf, 2), 1e-6)          # smoothing INSIDE the object only
        yy, xx = np.nonzero(m)
        sub = slice(None) if yy.size <= 4000 else slice(None, None, yy.size // 4000 + 1)
        fy = (yy + p0).astype(np.float32) / max(h - 1, 1)
        fx = (xx + q0).astype(np.float32) / max(w - 1, 1)
        dv = db[yy, xx]
        A = np.stack([np.ones(fy[sub].size, np.float32), fx[sub], fy[sub]], 1)
        coef = np.linalg.lstsq(A, dv[sub], rcond=None)[0]
        plane = coef[0] + coef[1] * fx + coef[2] * fy
        resid = sm[yy, xx] - plane
        med = float(np.median(dv))
        if kind == "ground":
            relief = 0.6                                               # a smooth surface (no bumps)
        elif kind == "person" or med >= 0.45:
            relief = studio["relief"]                                  # keeps shape: no cardboard cut-outs
        else:
            relief = 1.0
        out[yy + p0, xx + q0] = plane + relief * resid
        if kind == "person":
            pops[yy + p0, xx + q0] = 1.0
        elif 0.01 < area < 0.35 and med > near and kind == "thing":
            borders = (x0 == 0) + (x1 == w) + (y0 == 0)
            if borders < 2:
                near, subject = med, (yy + p0, xx + q0)
    if sky.any():                                                      # the sky goes to the far end
        rest = out[~sky]
        far = max(0.0, float(np.quantile(rest, 0.005)) - 0.02) if rest.size else 0.0
        out[sky] = np.minimum(out[sky], far)
    if not pops.any() and subject is not None:                         # no person seen -> the nearest object
        pops[subject] = 1.0
    if pops.any():
        kinds.append("_subject")                                       # (internal marker: a clear main subject)
    if pops.any() and studio["subject_pop"] > 0:
        soft = _box(pops, 2)
        out = out + soft * studio["subject_pop"] * (0.35 + 0.65 * np.clip(out, 0, 1))
    return np.clip(out, 0, 1).astype(np.float32), kinds


# ------------------------------------------------------------------ depth follows motion (propagation)
_TL = threading.local()


def motion(prev_g, cur_g):
    """Optical flow between two small grey frames (backward cur->prev, forward prev->cur), computed side by side
    for a batch - every worker thread has its own flow engine (they are not safe to share)."""
    cv2 = _cv2()
    if getattr(_TL, "dis", None) is None:
        _TL.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a = np.ascontiguousarray(np.clip(prev_g * 255.0, 0, 255).astype(np.uint8))
    b = np.ascontiguousarray(np.clip(cur_g * 255.0, 0, 255).astype(np.uint8))
    return _TL.dis.calc(b, a, None), _TL.dis.calc(a, b, None)


def propagate(prev_d, prev_g, cur_d, cur_g, alpha, flow=None):
    """Carry the previous frame's finished depth along the motion and blend it in where the move is reliable.
    -> (depth, flicker = mean difference to the carried depth where reliable)."""
    from .motion_colour import _remap
    back, fwd = flow if flow is not None else motion(prev_g, cur_g)
    wd = _remap(prev_d, back)
    wg = _remap(prev_g, back)
    fwd_at = np.stack([_remap(fwd[..., 0], back), _remap(fwd[..., 1], back)], -1)
    loop = np.hypot(back[..., 0] + fwd_at[..., 0], back[..., 1] + fwd_at[..., 1])
    v = np.exp(-loop ** 2) * (np.abs(wg - cur_g) < 0.08)
    vs = float(v.sum())
    flicker = float((np.abs(cur_d - wd) * v).sum() / vs) if vs > 1 else 0.0
    a = alpha * v
    return (cur_d * (1 - a) + wd * a).astype(np.float32), flicker


def edge_alignment(d, gray):
    """Share of the depth's object borders that sit on a real edge of the picture (0..1)."""
    cv2 = _cv2()
    j = _jump(d) > EDGE_MIN
    if j.sum() < 20:
        return 1.0
    pic = cv2.Canny((np.clip(gray, 0, 1) * 255).astype(np.uint8), 30, 90) > 0
    pic = cv2.dilate(pic.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float((j & pic).sum() / j.sum())


def haze_bias(rgb, amount):
    """Atmospheric perspective (dark-channel prior): hazy, washed-out areas are far away, clear dark-rich areas
    are near. rgb (h,w,3) 0..1 -> a small depth correction (1 = near), zero-mean, within +-amount/2.
    Nothing is added when the picture shows no real haze difference."""
    cv2 = _cv2()
    if amount <= 0:
        return np.zeros(rgb.shape[:2], np.float32)
    dark = cv2.erode(rgb.min(2), np.ones((9, 9), np.uint8))
    air = max(float(np.percentile(rgb.min(2), 99)), 0.25)
    haze = cv2.GaussianBlur(np.clip(dark / air, 0, 1).astype(np.float32), (0, 0), 6)
    spread = float(haze.std())
    if spread < 0.05:
        return np.zeros(haze.shape, np.float32)
    bias = -(haze - float(np.median(haze))) / max(spread * 4, 0.2)
    return (np.clip(bias, -0.5, 0.5) * amount).astype(np.float32)


# ------------------------------------------------------------------ the whole studio
class Studio3D:
    def __init__(self, preset_key, device="cpu", log=print, segmenter=None, paint=True, base_guided=0.3,
                 seg_every=1, learned=None, painter=None, matter=None):
        self.studio = dict(STUDIO.get(preset_key, STUDIO["cinema"]))
        self.device, self.log, self.seg, self.paint = device, log, segmenter, paint
        self.painter, self.matter = painter, matter     # 🖌 AI painting, 🪶 soft-edge matting (both optional)
        self.base_guided = float(base_guided)
        self.haze = float(os.environ.get("CINEMA3D_HAZE", self.studio.get("haze", 0.06)))     # 0 = off
        self.guided = max(0.45, self.base_guided)
        self.alpha = 0.5
        self.start_scale = 1.0              # where a new scene starts (📚 learned from earlier movies)
        lr = learned or {}
        if lr.get("n"):
            self.start_scale = float(np.clip(lr.get("scale", 1.0), 0.8, 1.0))
            self.alpha = float(np.clip(lr.get("alpha", 0.5), 0.4, 0.8))
            self.guided = float(np.clip(lr.get("guided", self.guided), max(0.45, self.base_guided), 0.85))
        self.scales = {}                    # (block start, scene) -> 3D strength factor (auto-corrected)
        self.block_stats = {}               # block start -> list of invented-picture shares
        self.redone = set()
        self.totals = dict(frames=0, objects=0, people=0, sky=0, plate=0.0, holes=0.0, eased=0, refine=0,
                           steady=0, flicker=0.0, align=0.0)
        self.pool = ThreadPoolExecutor(max_workers=WORKERS)   # all CPU cores but one (frames side by side)
        self.seg_every = self.seg_base = int(seg_every)
        self._seg_n, self._groups = 0, None
        self.seg_frames = self.seg_hits = self.seg_seen = 0
        self.t_studio = self.t_seg = 0.0
        self.lock = threading.Lock()
        self.start = 0
        self.reset(0)

    # ---------------------------------------------------- per block
    def reset(self, start):
        """New block of the movie: the motion memory and the clean plate start fresh."""
        self.start = start
        self.prev = None                    # (scene, depth small, gray small, depth-map id)
        self.plate = None                   # (scene, img, depth, small frame)
        self.block_stats[start] = []
        self._bridge = None
        self._still = []
        self._prev_eyes = None              # (scene, left, right) of the last finished frame (refinement)
        self._last_matted = None

    def scale(self, sid):
        return self.scales.get((self.start, sid), self.start_scale)

    # ---------------------------------------------------- stages 1 + 2 (+ propagation, refinement)
    def refine(self, norm, frames, sids, keys=None):
        """norm (B,1,h,w) torch depth 0..1, frames (B,3,H,W) torch 0..1, sids scene ids -> refined norm.
        keys: per frame its depth map object - a frame that repeats the previous frame's depth map (repeated
        frame / reused AI result) reuses the finished result instead of doing the work again."""
        import time
        import torch
        import torch.nn.functional as F
        t0 = time.perf_counter()
        B, _, h, w = norm.shape
        ws = min(WORK, w)
        hs = max(8, int(round(h * ws / w)))
        g = F.interpolate(frames, size=(hs, ws), mode="area")
        g = (0.299 * g[:, 0:1] + 0.587 * g[:, 1:2] + 0.114 * g[:, 2:3])
        ds = F.interpolate(norm.float(), size=(hs, ws), mode="area")
        gray = g.float().cpu().numpy()[:, 0].astype(np.float32)          # one copy to the CPU per batch
        ds = ds.cpu().numpy()[:, 0].astype(np.float32)
        keys = list(keys) if keys is not None else [None] * B
        repeat = [k > 0 and keys[k] is not None and keys[k] is keys[k - 1] and sids[k] == sids[k - 1]
                  for k in range(B)]
        if B and keys[0] is not None and self.prev is not None and self.prev[3] is keys[0] \
                and self.prev[0] == sids[0]:
            repeat[0] = True
        work = [k for k in range(B) if not repeat[k]]
        groups = [None] * B
        if self.seg is not None and work:
            todo = [k for k in work if (self._seg_n + work.index(k)) % self.seg_every == 0]
            self._seg_n += len(work)
            ts = time.perf_counter()
            try:
                gt = self.seg.groups_torch(frames[todo] if len(todo) < B else frames, max(hs, ws))
                gt = gt.cpu().numpy().astype(np.uint8)
                cv2 = _cv2()
                for j, k in enumerate(todo if len(todo) < B else range(B)):
                    groups[k] = cv2.resize(gt[j], (ws, hs), interpolation=cv2.INTER_NEAREST)
                last = None
                for k in range(B):                                   # frames in between: the last labels
                    last = groups[k] if groups[k] is not None else (last if last is not None else self._groups)
                    groups[k] = last
                self._groups = last
                self.t_seg += time.perf_counter() - ts
                self.seg_frames += len(todo)
            except Exception as e:      # noqa  segmentation is a helper, never a reason to stop
                self.log(f"🎬 Studio 3D: segmentation switched off ({type(e).__name__}: {str(e)[:80]})")
                self.seg = None
                groups = [None] * B

        prev_g = [gray[k - 1] if k else (self.prev[2] if self.prev is not None and self.prev[2].shape ==
                                         gray[0].shape else None) for k in range(B)]

        def one(k):
            lab, n = roto(ds[k], groups[k])
            dk, kinds = object_depth(ds[k], gray[k], lab, n, groups[k], self.studio)
            fl = motion(prev_g[k], gray[k]) if prev_g[k] is not None else None
            return dk, kinds, fl

        res = dict(zip(work, self.pool.map(one, work)))
        outs = []
        for k in range(B):
            t = self.totals
            if repeat[k]:
                dk = self.prev[1]
                t["reused"] = t.get("reused", 0) + 1
            else:
                dk, kinds, fl = res[k]
                same = self.prev is not None and self.prev[0] == sids[k] and self.prev[1].shape == dk.shape
                if same:
                    dk, flk = propagate(self.prev[1], self.prev[2], dk, gray[k], self.alpha, flow=fl)
                    self._flicker(flk)
                if groups[k] is not None:
                    hit = any(x in ("person", "sky", "ground") for x in kinds)
                    self.seg_seen += 1
                    self.seg_hits += hit
                    t["seg_seen"] = t.get("seg_seen", 0) + 1
                    t["seg_hits"] = t.get("seg_hits", 0) + hit
                t["objects"] += sum(1 for x in kinds if not x.startswith("_"))
                t["people"] += kinds.count("person")
                t["sky"] += int("sky" in kinds)
                if t["frames"] % 4 == 0:                              # the edge check needs no every-frame run
                    self._align(edge_alignment(dk, gray[k]))
            t["frames"] += 1
            self.prev = (sids[k], dk, gray[k], keys[k])
            outs.append(dk)
        if self.haze > 0:                                              # 🌫 atmospheric depth cue
            rgb = F.interpolate(frames, size=(hs, ws), mode="area").float().cpu().numpy().transpose(0, 2, 3, 1)
            for k in range(B):
                if not repeat[k]:
                    outs[k] = np.clip(outs[k] + haze_bias(rgb[k], self.haze), 0, 1)
        delta = torch.from_numpy(np.stack(outs) - ds)[:, None].to(norm.device)
        delta = F.interpolate(delta.float(), size=(h, w), mode="bilinear", align_corners=False)
        out = (norm + delta).clamp(0, 1)
        from .stereo import guided_filter
        out = guided_filter(out, frames, radius=4, eps=1e-3, amount=self.guided)    # depth refinement
        if self.matter is not None:                    # 🪶 soft edges where people / a main subject are
            rows = []
            for k in range(B):
                if repeat[k] and self._last_matted is not None and self._last_matted.shape == out[k].shape:
                    rows.append(self._last_matted)
                    continue
                kinds = res[k][1] if k in res else []
                if "person" in kinds or "_subject" in kinds:
                    try:
                        m = self.matter.soften(out[k], frames[k])
                        self.totals["matted"] = self.totals.get("matted", 0) + 1
                    except Exception as e:      # noqa  matting is a helper, never a reason to stop
                        self.log(f"🪶 soft-edge matting switched off ({type(e).__name__}: {str(e)[:80]})")
                        self.matter = None
                        m = out[k]
                else:
                    m = out[k]
                rows.append(m)
                self._last_matted = m
                if self.matter is None:
                    rows += [out[j] for j in range(k + 1, B)]
                    break
            out = torch.stack(rows)
        self.t_studio += time.perf_counter() - t0
        self._seg_check()
        return out

    def _seg_check(self):
        """📚 Wasted work: segmentation that hardly ever finds people, sky or ground runs less often (and comes
        back to full rate as soon as it does find them)."""
        if self.seg is None or self.seg_seen < 200:
            return
        hits = self.seg_hits / self.seg_seen
        if hits < 0.03 and self.seg_every < 4:
            self.seg_every = min(4, self.seg_every * 2)
            self.log(f"📚 Studio 3D: the segmentation hardly finds people / sky / ground here - running it on every "
                     f"{self.seg_every}th frame (faster, same result)")
        elif hits > 0.1 and self.seg_every > self.seg_base:
            self.seg_every = self.seg_base
            self.log("📚 Studio 3D: people / sky / ground found again - segmentation back on every frame it needs")
        self.seg_seen = self.seg_hits = 0

    def _flicker(self, fl):
        t = self.totals
        t["flicker"] = fl if not t.get("_fl") else 0.95 * t["flicker"] + 0.05 * fl
        t["_fl"] = True
        if t["flicker"] > 0.03 and self.alpha < 0.8:
            self.alpha = min(0.8, self.alpha + 0.02)
            t["steady"] += 1
        elif t["flicker"] < 0.012 and self.alpha > 0.4:
            self.alpha = max(0.4, self.alpha - 0.01)

    def _align(self, al):
        t = self.totals
        t["align"] = al if not t.get("_al") else 0.8 * t["align"] + 0.2 * al
        t["_al"] = True
        if t["align"] < 0.55 and self.guided < 0.85:
            self.guided = min(0.85, self.guided + 0.02)
            t["refine"] += 1
        elif t["align"] > 0.75 and self.guided > max(0.45, self.base_guided):
            self.guided = max(max(0.45, self.base_guided), self.guided - 0.01)

    # ---------------------------------------------------- shot-by-shot: depth bridge across cuts
    BRIDGE = 12              # frames over which a very different next shot is eased in

    def bridge(self, sids, plist):
        """Ease the screen plane and depth amount into a new shot when they differ a lot from the last shot."""
        st = getattr(self, "_bridge", None)
        for sid, p in zip(sids, plist):
            if st is None or st["sid"] != sid:
                if st is not None and (abs(p["convergence"] - st["conv"]) > 0.08
                                       or abs(p["budget_px"] - st["bud"]) > 0.25 * max(st["bud"], 1e-6)):
                    st = dict(sid=sid, n=0, c0=st["conv"], b0=st["bud"], conv=st["conv"], bud=st["bud"], on=True)
                    self.totals["bridges"] = self.totals.get("bridges", 0) + 1
                else:
                    st = dict(sid=sid, n=self.BRIDGE, c0=p["convergence"], b0=p["budget_px"], on=False)
            if st["on"] and st["n"] < self.BRIDGE:
                a = (st["n"] + 1) / self.BRIDGE
                a = a * a * (3 - 2 * a)                          # smooth ease in/out
                p["convergence"] = st["c0"] + (p["convergence"] - st["c0"]) * a
                f = (st["b0"] + (p["budget_px"] - st["b0"]) * a) / max(p["budget_px"], 1e-6)
                for k in ("budget_px", "pop_px", "bg_px"):
                    p[k] = p[k] * f
                st["n"] += 1
            st["conv"], st["bud"] = p["convergence"], p["budget_px"]
        self._bridge = st

    # ---------------------------------------------------- stage 3: clean plates for painting
    def plates(self, frames, norm, sids):
        """Clean background plate for every frame of the batch: the furthest picture seen at each place while
        the camera held still in this shot -> (img (B,3,H,W), plate depth (B,1,H,W), current depth (B,1,H,W))."""
        import torch
        import torch.nn.functional as F
        if not self.paint:
            return None
        B, _, H, W = frames.shape
        d = F.interpolate(norm.float(), size=(H, W), mode="bilinear", align_corners=False)
        small = F.interpolate(frames.float(), size=(36, 64), mode="area")
        imgs, pds, any_still = [], [], False
        self._still = []
        for k in range(B):
            cur, cd, sm = frames[k:k + 1], d[k:k + 1], small[k:k + 1]
            p = self.plate
            still = p is not None and p[0] == sids[k] and float((sm - p[3]).abs().median()) < STILL
            if still:
                still = _plate_camera_still(p[3], sm)
            if not still:
                p = (sids[k], cur, cd, sm)
            else:
                bg = cd <= p[2] + 0.02                      # seen as far as (or further than) before: background
                p = (sids[k], torch.where(bg, cur, p[1]), torch.where(bg, cd, p[2]), p[3])
            self.plate = p
            any_still |= still
            self._still.append(bool(still))
            imgs.append(p[1])
            pds.append(p[2])
        if not any_still:                   # camera moving: no clean plate yet - skip the plate's eye views
            self.totals["plate_skipped"] = self.totals.get("plate_skipped", 0) + B
            return None
        return torch.cat(imgs), torch.cat(pds), d

    # ---------------------------------------------------- stage 3b: AI painting + eye-view refinement
    def post(self, both, info, sids):
        """After the eye views are made (both = left frames then right frames):
        🖌 paint what is still missing with the AI, then refine the eye views - soften the seams between painted
        and real picture, and keep painted areas steady from frame to frame while the camera holds still."""
        import time
        import torch
        import torch.nn.functional as F
        t0 = time.perf_counter()
        inv = info.get("invented")
        if inv is None:
            return both
        if self.painter is not None:
            try:
                n0 = self.painter.tiles
                both = self.painter.paint(both, inv)
                self.totals["ai_tiles"] = self.totals.get("ai_tiles", 0) + self.painter.tiles - n0
            except Exception as e:      # noqa  AI painting is a helper, never a reason to stop
                self.log(f"🖌 AI painting switched off ({type(e).__name__}: {str(e)[:80]})")
                self.painter = None
        invf = inv.float()
        # seams: a 2-px band around painted areas is blended with a softened copy (no visible cut line)
        grow = F.max_pool2d(invf, kernel_size=5, stride=1, padding=2)
        seam = (grow - invf).clamp(0, 1) * 0.5
        soft = F.avg_pool2d(both, 3, stride=1, padding=1, count_include_pad=False)
        both = both * (1 - seam) + soft * seam
        # steadiness: painted pixels follow the previous frame's painting while the camera holds still
        B = both.shape[0] // 2
        still = self._still if len(self._still) == B else [False] * B
        prev = self._prev_eyes
        rows_l, rows_r = [], []
        for k in range(B):
            L, R = both[k:k + 1], both[B + k:B + k + 1]
            if prev is not None and prev[0] == sids[k] and still[k] and prev[1].shape == L.shape:
                ml, mr = invf[k:k + 1] * 0.5, invf[B + k:B + k + 1] * 0.5
                L = L * (1 - ml) + prev[1] * ml
                R = R * (1 - mr) + prev[2] * mr
                self.totals["steadied_px"] = self.totals.get("steadied_px", 0) + 1
            rows_l.append(L)
            rows_r.append(R)
            prev = (sids[k], L, R)
        self._prev_eyes = prev
        self.t_post = getattr(self, "t_post", 0.0) + time.perf_counter() - t0
        return torch.cat(rows_l + rows_r)

    # ---------------------------------------------------- the director: checks + corrections
    def after_render(self, stats, sids):
        """stats from stereo.render_stereo: per frame share of each eye that was revealed ('holes') and the share
        that still had to be invented after the clean plate ('invented')."""
        if not stats or "invented" not in stats:
            return
        inv, holes = stats["invented"], stats["holes"]
        target = self.studio["hole_target"]
        t = self.totals
        for k, sid in enumerate(sids):
            r = float(inv[k])
            key = (self.start, sid)
            s = self.scales.get(key, self.start_scale)
            if r > target:
                ns = max(0.72, s * 0.985)
            elif r < 0.6 * target:
                ns = min(1.0, s * 1.004)
            else:
                ns = s
            if ns < s - 1e-9 and s >= self.start_scale - 1e-3:
                t["eased"] += 1
            self.scales[key] = ns
            self.block_stats.setdefault(self.start, []).append(r)
            t["holes"] += float(holes[k])
            t["plate"] += max(0.0, float(holes[k]) - r)

    def wants_redo(self, start):
        """A block that was clearly off before the corrections settled is converted once more."""
        if start in self.redone:
            return False
        st = self.block_stats.get(start, [])
        if len(st) < 24:
            return False
        eased = min([v for (b, _), v in self.scales.items() if b == start] or [1.0])
        bad = float(np.mean(st[: max(1, len(st) // 3)])) > 1.3 * self.studio["hole_target"]
        if eased < 0.9 and bad:
            self.redone.add(start)
            return True
        return False

    def block_report(self, start):
        st = self.block_stats.get(start, [])
        if not st:
            return ""
        sc = [v for (b, _), v in self.scales.items() if b == start]
        return (f"🎬 Studio 3D block check: invented picture {np.mean(st) * 100:.2f}% per eye "
                f"(target {self.studio['hole_target'] * 100:.1f}%), 3D strength "
                f"{min(sc or [1.0]) * 100:.0f}-{max(sc or [1.0]) * 100:.0f}%")

    def report(self):
        t = self.totals
        n = max(t["frames"], 1)
        holes, plate = t["holes"], t["plate"]
        return (f"🎬 Studio 3D: {t['frames']} frames rotoscoped - {t['objects'] / n:.1f} objects per frame"
                + (f", {t['people']} people cut out" if t["people"] else "")
                + f"; depth follows motion (flicker {t['flicker'] * 100:.2f}%, steadied {t['steady']}x); "
                f"depth edges on picture edges {t['align'] * 100:.0f}% (refined {t['refine']}x); "
                f"revealed areas painted from real background: "
                f"{(plate / holes * 100) if holes > 0 else 0:.0f}%; scenes eased for clean edges: {t['eased']}; "
                f"depth bridges across cuts: {t.get('bridges', 0)}; repeated frames reused: {t.get('reused', 0)}; "
                + (f"AI-painted pieces: {t.get('ai_tiles', 0)}; " if self.painter is not None or t.get("ai_tiles")
                   else "")
                + (f"soft-edge mattes: {t.get('matted', 0)}; " if t.get('matted') else "") +
                f"blocks redone: {len(self.redone)} ({WORKERS} CPU cores, "
                f"{self.t_studio / n * 1000:.0f} ms per frame)")

    def learned(self):
        """What this movie taught: (mean final 3D strength of its scenes, motion steadiness, edge refinement,
        segmentation usefulness or None, ms per frame for Studio 3D and for the segmentation)."""
        sc = list(self.scales.values())
        n = max(self.totals["frames"], 1)
        seen = self.totals.get("seg_seen", 0)
        segu = self.totals.get("seg_hits", 0) / seen if seen >= 50 else None
        return dict(scale=float(np.mean(sc)) if sc else self.start_scale, alpha=self.alpha, guided=self.guided,
                    seg=segu, studio_ms=self.t_studio / n * 1000, seg_ms=self.t_seg / n * 1000)

    def close(self):
        self.pool.shutdown(wait=False)


def make(settings, preset_key, device, log, flat=False, learn_key=None, gpu=None):
    """The studio for a conversion, or None when switched off."""
    if not getattr(settings, "studio3d", True):
        return None
    seg = None
    try:
        from . import seg as _seg
        if _seg.is_installed():
            seg = _seg.get(device, log)
    except Exception:       # noqa
        seg = None
    log("🎬 Studio 3D on: 1 rotoscoping" + (" (AI segmentation)" if seg else " (depth borders)")
        + " -> 2 depth per object + motion + edge refinement + soft edges -> 3 clean-plate + AI painting"
        + " + eye-view refinement"
        + (" (2D output: no eye views to paint)" if flat else "") + ", with automatic checks and corrections")
    every = 1 if getattr(settings, "speed", "Quality") == "Quality" else 2     # AI labels every frame / every 2nd
    learned = None
    if learn_key:
        from . import learn3d
        learned = learn3d.studio_get(learn_key)
        if learned.get("n"):
            log(f"📚 Studio 3D starts from the corrections learned on {learned['n']} earlier movie(s) "
                f"(3D strength {min(1.0, max(0.8, learned.get('scale', 1))) * 100:.0f}%) - fewer corrections needed")
        if seg is not None and gpu:
            useful, n = learn3d.seg_get(gpu)
            if n >= 3 and useful is not None and useful < 0.03:
                every = max(every, 2)
                log("📚 the segmentation rarely found people / sky / ground in your earlier movies - it starts "
                    "on every 2nd frame (it speeds up again if this movie needs it)")
    painter = matter = None
    speed = getattr(settings, "speed", "Quality")
    backend = "cuda" if str(device).startswith("cuda") or getattr(device, "type", "") == "cuda" else "cpu"
    if not flat and getattr(settings, "ai_paint", True):
        try:
            from . import ai_paint
            painter = ai_paint.get(backend, log)
        except Exception:       # noqa
            painter = None
    if getattr(settings, "soft_edges", True) and speed != "Turbo":
        try:
            from . import matte
            matter = matte.get(device, log)
        except Exception:       # noqa
            matter = None
    return Studio3D(preset_key, device, log, segmenter=seg, paint=not flat,
                    base_guided=float(getattr(settings, "d_guided", 0.3)), seg_every=every, learned=learned,
                    painter=painter, matter=matter)
