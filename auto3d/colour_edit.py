# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🖌 Colour inspector & editor - the engine behind the full-screen window (colour_editor_gui.py).

After 🩺 colour check & repair (colour_qc) you can look at every place full size and change anything:
  • per place: ✓ use the repair, or ✕ keep the original colours (that kind of repair is then left out there);
  • ✨ highlight ANY area (brush, rectangle or free-hand outline) and the PROGRAM decides what is wrong there and
    repairs it the right way (smart_repair): left grey -> the colour it has in the frames around it or the colour
    around it; too red / too green / unreal skin / patchy colour / colour too strong for its light -> the same
    repair as 🖌 Fix the colours of an area (area_fix); a stray blotch -> painted from the colour around it (AI
    inpainting - LaMa - when installed); colour bleeding over an edge -> the colour snapped back to the picture's
    edges; flicker -> the colour of the frame before, moved along the motion;
  • brushes: 🩹 the repaired colour here, ↩ the original colour here, 🎨 paint a colour (picked from the film with
    the eyedropper, or chosen), ⚪ remove colour;
  • every edit can cover this frame, the whole place, or the whole shot - and follows the motion of the picture;
  • 🤖 AUTO REPAIR: the program itself decides everything - which repairs really made each place better (judge),
    keeps those, leaves out the rest, and saves the video without asking.
ONLY THE COLOUR is ever changed: the brightness - all the detail of the picture - stays exactly as it was.
Edits are saved next to the work files as you go, so nothing is lost if the program is closed."""
import json
import os
import threading
from collections import OrderedDict

import numpy as np

from . import colour_qc as Q

MASK_W = 960                     # edits are kept at this width (smooth when scaled up)
FLOW_W = 256
TOOLS = {"smart": "✨ Repair this area (the program decides)", "repair": "🩹 Use the repaired colour",
         "orig": "↩ Use the original colour", "paint": "🎨 Paint a colour", "grey": "⚪ Remove the colour"}
METHODS = {"grey": "left uncoloured - given the colour of the frames around it / of its surroundings",
           "blotch": "a stray patch of wrong colour - painted from the colour around it",
           "bleed": "colour bleeding over an edge - snapped back to the picture's edges",
           "flicker": "colour flickering - follows the frame before, along the motion",
           "pulse": "colour going bright and dull - its colour strength is kept steady with the frame before",
           "tint": "a wrong tint - matched to the colour around it"}


# ------------------------------------------------------------------ small helpers
def _cv2():
    import cv2
    return cv2


def resize_mask(m, w, h):
    cv2 = _cv2()
    if m.shape[1] == w and m.shape[0] == h:
        return m.astype(np.float32)
    return cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def feather(m, px):
    """Soft edge (px pixels) so a repair blends in."""
    if px <= 0:
        return np.clip(m.astype(np.float32), 0, 1)
    cv2 = _cv2()
    k = int(px) * 2 + 1
    return np.clip(cv2.GaussianBlur(m.astype(np.float32), (k, k), 0), 0, 1)


def ring(mask, px=12):
    cv2 = _cv2()
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return (cv2.dilate(mask.astype(np.uint8), k) > 0) & ~mask


def flow_move(mask, L_from, L_to):
    """Move a mask from one frame to the next along the motion of the picture (optical flow)."""
    cv2 = _cv2()
    h, w = L_to.shape
    s = min(1.0, FLOW_W / w)
    sz = (max(8, int(w * s)), max(8, int(h * s)))
    a = cv2.resize(L_from.astype(np.float32), sz).astype(np.uint8)
    b = cv2.resize(L_to.astype(np.float32), sz).astype(np.uint8)
    fl = cv2.calcOpticalFlowFarneback(b, a, None, 0.5, 3, 15, 3, 5, 1.2, 0)      # where each new pixel came from
    fl = cv2.resize(fl, (w, h)) / s
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(mask.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ------------------------------------------------------------------ ✨ the program decides
def diagnose(rgb, mask, prev=None, skin=None):
    """What is wrong in the highlighted area? -> (method, why). prev = (L, a, b) of the frame before."""
    L, a, b = Q.lab(rgb)
    m = mask > 0.5
    if m.sum() < 4:
        return "blotch", METHODS["blotch"]
    r = ring(m, max(6, int(0.01 * L.shape[1])))
    c_in = np.hypot(a[m], b[m])
    c_ring = np.hypot(a[r], b[r]) if r.any() else np.array([0.0])
    # 1. left grey while the surroundings (or the frame before) are coloured
    if np.median(c_in) < Q.GREY_C + 2 and (np.median(c_ring) > Q.GREY_RING or (
            prev is not None and np.median(np.hypot(prev[1][m], prev[2][m])) > Q.GREY_RING)):
        return "grey", METHODS["grey"]
    # 2. a small stray patch of a colour that does not belong to its surroundings -> blotch
    cv2 = _cv2()
    gL = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1))
    gC = np.hypot(np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)),
                  np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)))
    edge = float(np.mean(gL[m] > 60))                 # the picture's own edges inside the area
    if r.any():                                       # a colour that does not belong to its surroundings
        d = np.hypot(np.median(a[m]) - np.median(a[r]), np.median(b[m]) - np.median(b[r]))
        steady = float(np.std(a[r]) + np.std(b[r])) < 12
        if d > Q.BLOTCH_DEV and steady and edge < 0.03 and m.mean() < 0.02:    # (blotches are small)
            return "blotch", METHODS["blotch"]
    # 3. only stronger / weaker than the frame before (moved along the motion), same hue -> pulsing
    if prev is not None:
        from . import colour_pulse as CP
        wa, wb, ok = Q.carried(prev[0], prev[1], prev[2], L)
        ratio, only_strength = CP.area_ratio(a, b, wa, wb, m & ok)
        if abs(ratio - 1.0) > 0.07 and only_strength > 0.7:
            return "pulse", METHODS["pulse"]
    # 3b. the same checks as 🖌 Fix the colours of an area (area_fix): too red / green, unreal skin, patchy, shading
    try:
        from . import area_fix as AF
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        Lc, ac, bc = L[y0:y1, x0:x1], a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        found = (AF.problems(AF.centre(Lc), AF.centre(ac), AF.centre(bc)) if min(Lc.shape) >= 10 else
                 AF.problems(Lc, ac, bc)) - {"grey"}
        if found:
            return "areafix:" + ",".join(sorted(found)), ", ".join(AF.WORDS[k] for k in AF.WORDS if k in found) + \
                " - corrected (the same repair as 🖌 Fix the colours of an area)"
    except Exception:       # noqa
        pass
    # 4. colour spilling across an edge of the picture -> bleeding
    if m.sum() > 50 and edge > 0.02 and np.mean((gC[m] > 18) & (gL[m] < 25)) > 0.12:
        return "bleed", METHODS["bleed"]
    # 5. changed against the frame before (moved along the motion) -> flicker
    if prev is not None:
        wa, wb, ok = Q.carried(prev[0], prev[1], prev[2], L)
        u = m & ok
        if u.sum() > 20 and float(np.hypot(a - wa, b - wb)[u].mean()) > Q.FLICK_MIN * 2:
            return "flicker", METHODS["flicker"]
    # 6. a colour that does not belong to its surroundings
    if r.any():
        d = np.hypot(np.median(a[m]) - np.median(a[r]), np.median(b[m]) - np.median(b[r]))
        if d > Q.BLOTCH_DEV * 0.6:
            return "blotch", METHODS["blotch"]
    return "tint", METHODS["tint"]


def smart_repair(rgb, mask, method, prev=None, skin=None, painter=None, soft=4):
    """Repair the highlighted area with the chosen method -> new frame (only the colour changes)."""
    L, a, b = Q.lab(rgb)
    m = mask > 0.5
    if not m.any():
        return rgb
    na, nb = a.copy(), b.copy()
    if method in ("grey", "flicker") and prev is not None:
        wa, wb, ok = Q.carried(prev[0], prev[1], prev[2], L)
        use = m & ok & ((np.hypot(wa, wb) > Q.GREY_RING) if method == "grey" else True)
        na, nb = np.where(use, wa, na), np.where(use, wb, nb)
        rest = m & ~use
        if rest.any():
            na, nb = Q._inpaint_ab(Q.rgb_from(L, na, nb), L, na, nb, rest, painter)
    elif method == "pulse" and prev is not None:
        from . import colour_pulse as CP
        wa, wb, ok = Q.carried(prev[0], prev[1], prev[2], L)
        ratio, _ = CP.area_ratio(a, b, wa, wb, m & ok)
        g = float(np.clip(ratio, CP.GMIN, CP.GMAX))
        na, nb = np.where(m, a * g, a), np.where(m, b * g, b)
    elif method == "bleed":
        ga, gb = Q._guided_ab(L, a, b)
        na, nb = np.where(m, ga, a), np.where(m, gb, b)
    elif method.startswith("areafix:"):
        from . import area_fix as AF
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        fa, fb = AF.auto(L[y0:y1, x0:x1], a[y0:y1, x0:x1].copy(), b[y0:y1, x0:x1].copy(), None, skin,
                         found=set(method.split(":", 1)[1].split(",")))
        na[y0:y1, x0:x1], nb[y0:y1, x0:x1] = fa, fb
    elif method == "tint":
        r = ring(m, max(6, int(0.01 * L.shape[1])))
        if r.any():
            da, db = np.median(a[r]) - np.median(a[m]), np.median(b[r]) - np.median(b[m])
            na, nb = np.where(m, a + da, a), np.where(m, b + db, b)
    else:                                             # blotch / grey without a frame before
        na, nb = Q._inpaint_ab(rgb, L, a, b, m, painter)
    k = feather(m, soft)
    return Q.rgb_from(L, a * (1 - k) + na * k, b * (1 - k) + nb * k)


def judge(before, after, flags):
    """🤖 Did the repair really make this frame better? -> True / False (the program decides)."""
    if before is None or after is None:
        return True
    Lb, ab, bb = Q.lab(before)
    La, aa, ba = Q.lab(after)
    score = lambda L, a, b: (float(Q.blotch_mask(L, a, b).mean()) * 400 + Q.bleed_share(L, a, b) * 50 +   # noqa
                             float(Q.grey_mask(L, a, b).mean()) * 300)
    sb, sa = score(Lb, ab, bb), score(La, aa, ba)
    if flags & {"flicker", "pulse", "drift", "face", "red", "greenc", "green", "patchy", "shade"}:
        return True                                   # measured against other frames / the scene: trust the check
    return sa <= sb + 1e-6


# ------------------------------------------------------------------ the session
class Session:
    """Everything the editor shows and changes for one colorized video and its repaired copy."""

    def __init__(self, colorized, repaired, report, reader=None, painter=None, cache=48):
        self.colorized, self.repaired, self.report = colorized, repaired, report
        self.reader, self.painter = reader, painter
        self.fps = float(report.get("fps") or 25.0)
        self.n = int(report.get("frames") or len(report.get("flags") or []))
        self.flags = [set(f) for f in report.get("flags") or []]
        self.scene = list(report.get("scene") if report.get("scene") is not None else [0] * self.n)
        self.tints = report.get("tints") or {}
        self.skins = report.get("skins") or {}
        self.pulse = report.get("pulse") or {}
        self.events = [tuple(e) for e in report.get("events") or []]
        self.decisions = {}                           # event index -> "repair" | "keep"
        self.ops = []                                 # the edits
        self.undone = []
        self._cache = OrderedDict()
        self._csize = cache
        self._lock = threading.Lock()
        self.state_path = os.path.splitext(repaired)[0] + " - my colour edits.npz" if repaired else None
        self.load()

    # ---- frames
    def frame_of(self, t):
        return max(0, min(self.n - 1, int(t * self.fps)))

    def t_of(self, i):
        return (i + 0.5) / self.fps

    def raw(self, which, i):
        """Frame i of the colorized ('orig') or repaired ('rep') video (cached)."""
        path = self.colorized if which == "orig" else (self.repaired or self.colorized)
        key = (which, i)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        if self.reader:
            fr = self.reader(path, self.t_of(i))
        else:
            from . import ffmpeg_io as fio
            if not hasattr(self, "_info"):
                self._info = {}
            if path not in self._info:
                self._info[path] = fio.probe(path)
            rd = fio.FrameReader(self._info[path], i, 1)      # (the same exact frame the repair and saving use)
            try:
                got = rd.read(1)
            finally:
                rd.close()
            fr = got[0].copy() if got is not None else None
        with self._lock:
            self._cache[key] = fr
            while len(self._cache) > self._csize:
                self._cache.popitem(last=False)
        return fr

    def event_frames(self, e):
        a, b = self.events[e][0], self.events[e][1]
        return self.frame_of(a + 0.25 / self.fps), max(self.frame_of(a + 0.25 / self.fps), self.frame_of(b) - (
            1 if b * self.fps == int(b * self.fps) else 0))

    def events_at(self, i):
        out = []
        for k, (a, b, kind, n) in enumerate(self.events):
            f0, f1 = self.event_frames(k)
            if f0 <= i <= f1:
                out.append(k)
        return out

    def shot_frames(self, i):
        s = self.scene[i] if i < len(self.scene) else 0
        f0 = i
        while f0 > 0 and self.scene[f0 - 1] == s:
            f0 -= 1
        f1 = i
        while f1 < self.n - 1 and self.scene[f1 + 1] == s:
            f1 += 1
        return f0, f1

    def kept_flags(self, i):
        """The repairs that stay in frame i (kinds you set to ✕ keep original are left out)."""
        f = set(self.flags[i]) if i < len(self.flags) else set()
        for k in self.events_at(i):
            if self.decisions.get(k) == "keep":
                f.discard(self.events[k][2])
        return f

    def decide(self, e, what):
        self.decisions[e] = what
        self.save()

    def status(self, e):
        f0, f1 = self.event_frames(e)
        edited = any(op["f0"] <= f1 and op["f1"] >= f0 for op in self.ops)
        return ("🖌" if edited else "") + ("✕" if self.decisions.get(e) == "keep" else "✓")

    # ---- the picture of frame i as it will be saved
    def base(self, i, prev=None):
        """Frame i after the repairs you keep (before your brush edits)."""
        orig = self.raw("orig", i)
        kept = self.kept_flags(i)
        if orig is None:
            return None
        if kept == (self.flags[i] if i < len(self.flags) else set()):
            rep = self.raw("rep", i)
            return rep if rep is not None else orig
        if not kept:
            return orig
        sid = int(self.scene[i]) if i < len(self.scene) else 0
        out, _ = Q.fix_frame(orig, kept, self.tints.get(sid, (0.0, 0.0)), prev, self.painter, self.skins.get(sid),
                             self.pulse.get(i))
        return out

    def final(self, i, prev_out=None):
        """Frame i exactly as it will be saved (repairs you keep + every edit)."""
        fr = self.base(i, None)
        if fr is None:
            return None
        return self.apply_ops(fr, i, prev_out)

    def mask_at(self, op, i):
        """An edit's area in frame i - moved along the motion from the frame where you made it."""
        h, w = op["shape"]
        m = op["mask"].astype(np.float32) / 255.0
        if not op.get("follow") or i == op["anchor"]:
            return m
        cache = op.setdefault("_moved", {})
        if i in cache:
            return cache[i]
        step = 1 if i > op["anchor"] else -1
        j, cur = op["anchor"], m
        Lj = self._small_L(j, w, h)
        while j != i:
            nj = j + step
            if nj in cache:
                cur, j, Lj = cache[nj], nj, self._small_L(nj, w, h)
                continue
            Ln = self._small_L(nj, w, h)
            if Lj is None or Ln is None:
                break
            cur = flow_move(cur, Lj, Ln)
            cache[nj], j, Lj = cur, nj, Ln
        return cur

    def _small_L(self, i, w, h):
        fr = self.raw("orig", i)
        if fr is None:
            return None
        cv2 = _cv2()
        sm = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        return Q.lab(sm)[0]

    def apply_ops(self, fr, i, prev_out=None):
        ops = [op for op in self.ops if op["f0"] <= i <= op["f1"]]
        if not ops:
            return fr
        H, W = fr.shape[:2]
        out = fr
        for op in ops:
            m = resize_mask(self.mask_at(op, i), W, H)
            if m.max() < 0.02:
                continue
            k = feather(m, op.get("soft", 4))
            tool = op["tool"]
            if tool == "smart":
                prev = Q.lab(prev_out) if prev_out is not None else self._prev_lab(i)
                sid = int(self.scene[i]) if i < len(self.scene) else 0
                out = smart_repair(out, m, op["method"], prev, self.skins.get(sid), self.painter,
                                   op.get("soft", 4))
                continue
            L, a, b = Q.lab(out)
            if tool == "repair":
                src = self.raw("rep", i)
                _, na, nb = Q.lab(src if src is not None else out)
            elif tool == "orig":
                _, na, nb = Q.lab(self.raw("orig", i))
            elif tool == "paint":
                na, nb = np.full_like(a, op["ab"][0]), np.full_like(b, op["ab"][1])
            else:                                     # grey
                na, nb = np.zeros_like(a), np.zeros_like(b)
            out = Q.rgb_from(L, a * (1 - k) + na * k, b * (1 - k) + nb * k)
        return out

    def _prev_lab(self, i):
        if i <= 0 or (i < len(self.scene) and self.scene[i] != self.scene[i - 1]):
            return None
        fr = self.base(i - 1)
        return Q.lab(fr) if fr is not None else None

    # ---- edits
    def add(self, tool, mask, i, where="frame", follow=True, soft=4, ab=None):
        """Add one edit. mask: float/bool array (any size) of the area in frame i. where: frame | place | shot.
        -> the edit (for ✨: with the method the program chose and why)."""
        cv2 = _cv2()
        h0, w0 = mask.shape
        s = min(1.0, MASK_W / w0)
        w, h = max(2, int(w0 * s)), max(2, int(h0 * s))
        m8 = (cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
        if where == "place":
            evs = self.events_at(i)
            rng = [self.event_frames(e) for e in evs] or [(i, i)]
            f0, f1 = min(r[0] for r in rng), max(r[1] for r in rng)
        elif where == "shot":
            f0, f1 = self.shot_frames(i)
        else:
            f0 = f1 = i
        op = dict(tool=tool, mask=m8, shape=(h, w), anchor=i, f0=f0, f1=f1, follow=bool(follow), soft=soft,
                  ab=list(ab) if ab is not None else None)
        if tool == "smart":
            fr = self.base(i)
            H, W = fr.shape[:2]
            sid = int(self.scene[i]) if i < len(self.scene) else 0
            op["method"], op["why"] = diagnose(fr, resize_mask(m8 / 255.0, W, H), self._prev_lab(i),
                                               self.skins.get(sid))
        self.ops.append(op)
        self.undone.clear()
        self.save()
        return op

    def undo(self):
        if self.ops:
            self.undone.append(self.ops.pop())
            self.save()
            return True
        return False

    def redo(self):
        if self.undone:
            self.ops.append(self.undone.pop())
            self.save()
            return True
        return False

    def clear(self, i):
        before = len(self.ops)
        self.ops = [op for op in self.ops if not (op["f0"] <= i <= op["f1"])]
        self.save()
        return before - len(self.ops)

    def changed(self):
        return bool(self.ops) or any(v == "keep" for v in self.decisions.values())

    # ---- 💾 edits survive a closed program
    def save(self):
        if not self.state_path:
            return
        try:
            meta = dict(decisions={str(k): v for k, v in self.decisions.items()},
                        ops=[{k: v for k, v in op.items() if k not in ("mask", "_moved")} for op in self.ops])
            arrays = {f"m{j}": op["mask"] for j, op in enumerate(self.ops)}
            tmp = self.state_path + ".tmp.npz"
            np.savez_compressed(tmp, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
            os.replace(tmp, self.state_path)
        except Exception:       # noqa  - saving edits never stops the editor
            pass

    def forget(self):
        """The video is finished (saved or not): the saved edits are not needed any more."""
        for p in (self.state_path, (self.state_path or "") + ".tmp.npz"):
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

    def load(self):
        if not self.state_path or not os.path.exists(self.state_path):
            return False
        try:
            z = np.load(self.state_path)
            meta = json.loads(bytes(z["meta"]).decode())
            self.decisions = {int(k): v for k, v in meta["decisions"].items()}
            self.ops = []
            for j, op in enumerate(meta["ops"]):
                op["mask"], op["shape"] = z[f"m{j}"], tuple(op["shape"])
                self.ops.append(op)
            return True
        except Exception:       # noqa
            return False

    # ---- 🤖 auto repair: the program decides
    def auto_decide(self, log=print, samples=3):
        """For every place: does the repair really make it better? Keep the repairs that do, leave out the rest."""
        kept = dropped = 0
        for e, (a, b, kind, n) in enumerate(self.events):
            f0, f1 = self.event_frames(e)
            idx = sorted({f0, (f0 + f1) // 2, f1})[:samples]
            votes = [judge(self.raw("orig", i), self.raw("rep", i), {kind}) for i in idx]
            good = sum(votes) * 2 >= len(votes)
            self.decisions[e] = "repair" if good else "keep"
            kept, dropped = kept + good, dropped + (not good)
        self.save()
        log(f"🤖 Auto repair: {kept} repair(s) made the colours better and are kept" +
            (f", {dropped} left out (no better than the original)." if dropped else "."))
        return kept, dropped

    # ---- 💾 write the video with every choice and edit
    def render(self, out_path, log=print, progress=None, stop=None, encoder=None):
        """Write the final video: the repairs you keep + all edits; sound and subtitles from the colorized film."""
        from . import ffmpeg_io as fio
        if not self.changed():
            return self.repaired
        info = fio.probe(self.colorized)
        W, H = info.width - info.width % 2, info.height - info.height % 2
        bitrate = max(4_000_000, int(os.path.getsize(self.colorized) * 8 / max(info.duration, 1) * 1.1))
        if encoder is None:
            try:
                from . import hardware
                hw = hardware.detect().encoders
            except Exception:       # noqa
                hw = ()
            encoder = fio.pick_encoder("auto", W, hw)
        tmp_video = os.path.splitext(out_path)[0] + ".video" + os.path.splitext(out_path)[1]
        ro = fio.FrameReader(info, 0, None, size=(W, H))
        rr = fio.FrameReader(fio.probe(self.repaired), 0, None, size=(W, H)) if self.repaired else None
        wr = fio.AsyncWriter(tmp_video, W, H, info.fps_str, encoder, bitrate)
        i, prev, done = 0, None, 0
        try:
            while True:
                if stop is not None and stop.is_set():
                    raise InterruptedError
                bo = ro.read(24)
                if bo is None:
                    break
                br = rr.read(len(bo)) if rr is not None else None
                out = []
                for j in range(len(bo)):
                    gi = i + j
                    if gi and gi < len(self.scene) and self.scene[gi] != self.scene[gi - 1]:
                        prev = None
                    orig = bo[j]
                    rep = br[j] if br is not None and j < len(br) else orig
                    allf = self.flags[gi] if gi < len(self.flags) else set()
                    kept = self.kept_flags(gi) if gi < len(self.flags) else set()
                    if kept == allf:
                        fr = rep
                    elif not kept:
                        fr = orig
                    else:
                        sid = int(self.scene[gi]) if gi < len(self.scene) else 0
                        fr, _ = Q.fix_frame(orig, kept, self.tints.get(sid, (0.0, 0.0)),
                                            Q.lab(prev) if prev is not None else None, self.painter,
                                            self.skins.get(sid), self.pulse.get(gi))
                    if any(op["f0"] <= gi <= op["f1"] for op in self.ops):
                        with self._lock:                # the frames being written are the real ones
                            self._cache[("orig", gi)], self._cache[("rep", gi)] = orig, rep
                        fr = self.apply_ops(fr, gi, prev)
                        done += 1
                    out.append(fr)
                    prev = fr
                i += len(bo)
                wr.write(np.stack(out))
                if progress:
                    progress(stage="💾 Saving your colour choices", fraction=min(1.0, i / max(self.n, 1)))
            wr.close()
        except BaseException:
            try:
                wr.abort()
            except Exception:       # noqa
                pass
            raise
        finally:
            for r in (ro, rr):
                try:
                    r and r.close()
                except Exception:       # noqa
                    pass
        r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", tmp_video, "-i", self.colorized, "-map", "0:v:0",
                     "-map", "1:a?", "-map", "1:s?", "-map_chapters", "1", "-c", "copy", out_path])
        try:
            os.remove(tmp_video)
        except OSError:
            pass
        if r.returncode != 0:
            raise RuntimeError("Could not finish the video: " + (r.stderr or "")[-300:])
        log(f"🖌 Saved with your choices: {sum(1 for v in self.decisions.values() if v == 'keep')} place(s) "
            f"kept original, {len(self.ops)} edit(s) on {done} frame(s).")
        return out_path

    # ---- what the window highlights
    def problem_mask(self, i, which="found"):
        """'found': where the check found a defect in this frame; 'changed': where the repair changed the colour."""
        orig = self.raw("orig", i)
        if orig is None:
            return None
        cv2 = _cv2()
        h, w = orig.shape[:2]
        s = min(1.0, Q.WORK_W / w)
        sz = (max(8, int(w * s)), max(8, int(h * s)))
        if which == "changed":
            rep = self.raw("rep", i)
            if rep is None:
                return None
            _, a1, b1 = Q.lab(cv2.resize(orig, sz, interpolation=cv2.INTER_AREA))
            _, a2, b2 = Q.lab(cv2.resize(rep, sz, interpolation=cv2.INTER_AREA))
            m = np.hypot(a1 - a2, b1 - b2) > 3.0
        else:
            L, a, b = Q.lab(cv2.resize(orig, sz, interpolation=cv2.INTER_AREA))
            m = Q.blotch_mask(L, a, b) | Q.grey_mask(L, a, b)
            try:
                from .green_haze import mask as gmask
                m = m | gmask(a, b, L)
            except Exception:       # noqa
                pass
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5


def ab_of_rgb(rgb):
    """The colour (a, b) of an RGB colour - for the 🎨 paint brush."""
    px = np.array([[rgb]], np.uint8)
    _, a, b = Q.lab(px)
    return float(a[0, 0]), float(b[0, 0])


