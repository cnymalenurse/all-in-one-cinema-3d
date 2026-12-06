# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🖌 Fix the colours of an area - YOU choose the area, the program (✨ Auto) or you (🎚 Manual) correct it.

Drag a box around the part of the picture whose colours look wrong (a face, a dress, a wall, the sky) and choose:
  ✨ Auto   - the program works out what is wrong there and repairs it, frame by frame: too red, too green,
              patchy colour on one surface, unreal skin on faces, colour too strong for its light, or no colour at
              all (then it takes the colour of what is around it);
  🎚 Manual - you set it: colour (hue turn), warmth, tint, colour strength, brightness - or 🎨 pick the exact
              colour it should be.
The fix is used for the time you choose (this scene, or from - to). With 🏃 Follow the area, the box moves with
the thing you marked (it is found again in every frame). Only colour changes - every detail and all the shading
stay (brightness only changes when you move the Brightness slider). The edge of the box is feathered, so nothing
shows where the fix ends. Several fixes are applied in ONE pass; the film as it was before is kept (↶ Previous
versions). Fixes you keep also teach Claude Colorizer AI (the corrected frames become lessons)."""
import os

import numpy as np

FEATHER = 0.12           # soft edge: share of the box size
SEARCH = 0.6             # following: how far (x box size) the area is looked for in the next frame
MATCH_OK = 0.45          # below this similarity the box stays where it was (the thing is hidden / gone)
GRAY_C = 4.0             # an area this colourless counts as "not coloured"
PATCH_AREA = 0.20        # patchy: this share of the box must be patchy (edges inside a small box look patchy too)

MANUAL_DEFAULTS = dict(hue=0.0, warmth=0.0, tint=0.0, sat=1.0, bright=0.0, colour=None, colour_amount=0.8,
                       only_like=True)
LIKE_DE = 16.0           # 🎯 "only this colour": how different a colour may be from the middle of the box


def new_fix(rect, t0, t1, mode="auto", params=None, follow=True):
    """rect = (x, y, w, h) as shares of the picture (0..1); t0 / t1 in seconds; mode 'auto' or 'manual'."""
    x, y, w, h = (float(v) for v in rect)
    x, y = min(max(x, 0.0), 0.99), min(max(y, 0.0), 0.99)
    w, h = min(max(w, 0.01), 1.0 - x), min(max(h, 0.01), 1.0 - y)
    p = dict(MANUAL_DEFAULTS)
    p.update(params or {})
    return dict(rect=(x, y, w, h), t0=float(t0), t1=float(max(t1, t0)), mode=mode, params=p, follow=bool(follow))


# ------------------------------------------------------------------ colour space (crop only - fast)
def to_lab(rgb):
    from .colorspace import rgb_to_lab
    x = np.ascontiguousarray((np.asarray(rgb, np.float32) / 255.0).transpose(2, 0, 1))[None]
    lab = rgb_to_lab(x)[0]
    return lab[0], lab[1], lab[2]


def to_rgb(L, a, b):
    from .colorspace import lab_to_rgb
    rgb = lab_to_rgb(np.stack([L, a, b])[None].astype(np.float32))[0]
    return np.clip(rgb.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def box_px(rect, W, H):
    x, y, w, h = rect
    x0, y0 = int(round(x * W)), int(round(y * H))
    x1, y1 = int(round((x + w) * W)), int(round((y + h) * H))
    return max(0, x0), max(0, y0), min(W, max(x1, x0 + 2)), min(H, max(y1, y0 + 2))


def like_mask(L, a, b, de=LIKE_DE):
    """🎯 Only the colour you marked: 1 for pixels like the middle of the box (the thing you drew the box around),
    falling to 0 for clearly different ones (sky, wall behind it)."""
    h, w = L.shape
    cy0, cy1, cx0, cx1 = int(h * 0.35), max(int(h * 0.65), int(h * 0.35) + 1), int(w * 0.35), \
        max(int(w * 0.65), int(w * 0.35) + 1)
    ma, mb = float(np.median(a[cy0:cy1, cx0:cx1])), float(np.median(b[cy0:cy1, cx0:cx1]))
    mL = float(np.median(L[cy0:cy1, cx0:cx1]))
    d2 = (a - ma) ** 2 + (b - mb) ** 2 + 0.25 * (L - mL) ** 2
    return np.exp(-d2 / (2 * de * de)).astype(np.float32)


def feather_mask(h, w, f=FEATHER):
    """1 inside, falling smoothly to 0 at the box edge."""
    fy, fx = max(1.0, h * f), max(1.0, w * f)
    yy = np.minimum(np.arange(h) + 0.5, h - np.arange(h) - 0.5) / fy
    xx = np.minimum(np.arange(w) + 0.5, w - np.arange(w) - 0.5) / fx
    m = np.clip(yy, 0, 1)[:, None] * np.clip(xx, 0, 1)[None, :]
    return (m * m * (3 - 2 * m)).astype(np.float32)                     # smoothstep


# ------------------------------------------------------------------ the corrections
def manual(L, a, b, p):
    """🎚 Your settings on the area (Lab): -> (L, a, b)."""
    p = dict(MANUAL_DEFAULTS, **(p or {}))
    if p.get("colour") is not None:                      # 🎨 the exact colour: its hue and strength, own shading
        ta, tb = (float(v) for v in p["colour"])
        k = float(np.clip(p.get("colour_amount", 0.8), 0, 1))
        ma, mb = float(a.mean()), float(b.mean())
        a = a + k * (ta - ma) - k * 0.5 * (a - ma)       # (its own variation kept, half as strong)
        b = b + k * (tb - mb) - k * 0.5 * (b - mb)
    if p["hue"]:
        r = np.radians(float(p["hue"]))
        a, b = a * np.cos(r) - b * np.sin(r), a * np.sin(r) + b * np.cos(r)
    a = a + 15.0 * float(p["tint"])                      # - green .. + magenta
    b = b + 15.0 * float(p["warmth"])                    # - blue .. + yellow
    s = float(p["sat"])
    a, b = a * s, b * s
    if p["bright"]:
        L = np.clip(L + float(p["bright"]), 0, 100)
    return L, a, b


def surround_colour(L, a, b, box, ring=0.35):
    """Average colour of what is around the box (for areas with no colour at all)."""
    H, W = L.shape
    x0, y0, x1, y1 = box
    dx, dy = int((x1 - x0) * ring) + 2, int((y1 - y0) * ring) + 2
    X0, Y0, X1, Y1 = max(0, x0 - dx), max(0, y0 - dy), min(W, x1 + dx), min(H, y1 + dy)
    m = np.zeros((Y1 - Y0, X1 - X0), bool)
    m[:] = True
    m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    ca, cb = a[Y0:Y1, X0:X1][m], b[Y0:Y1, X0:X1][m]
    if ca.size == 0:
        return None
    C = np.hypot(ca, cb)
    sel = C > GRAY_C
    if sel.sum() < 20:
        return None
    return float(np.median(ca[sel])), float(np.median(cb[sel]))


def grey_share(a, b):
    return float((np.hypot(a, b) < GRAY_C).mean())


def problems(L, a, b):
    """What is wrong in the area (the same rules as 🩺 colour check & repair) -> set of kinds."""
    from . import colour_extra as CE
    out = set()
    C = np.hypot(a, b)
    if grey_share(a, b) > 0.4:
        out.add("grey")
    if CE.red_mask(a, b, CE.RED_C * 0.8).mean() > 0.05 or CE.red_mask(a, b, CE.CAST_C, top=40.0).mean() > \
            CE.CAST_SHARE:
        out.add("red")
    if CE.green_mask(a, b, CE.GREEN_C).mean() > CE.GREEN_SHARE:
        out.add("greenc")
    try:
        if CE.bad_faces(L, a, b) > 0:
            out.add("face")
    except Exception:       # noqa
        pass
    hp = np.degrees(np.arctan2(b, a)) % 360
    sk = (hp >= 10) & (hp <= 100) & (C > 8) & (C < 70) & (L > 35)
    if sk.mean() > 0.04 and not CE.face_ok(float(a[sk].mean()), float(b[sk].mean())):
        out.add("skin")
    if min(L.shape) >= 24 and CE.patch_mask(L, a, b).mean() > PATCH_AREA:    # (a box is small: a clear share)
        out.add("patchy")
    if CE.shade_mask(L, a, b).mean() > 0.03:
        out.add("shade")
    return out


WORDS = {"grey": "no colour", "red": "too red", "greenc": "too green", "face": "unreal skin on a face",
         "skin": "unreal skin colour", "patchy": "patchy colour", "shade": "colour too strong for its light"}


def centre(x):
    """The middle 60 % of the box - where the thing you marked is (what is wrong is judged there, so a lawn or sky
    at the edge of your box does not count)."""
    h, w = x.shape[-2:]
    return x[..., int(h * 0.2):max(int(h * 0.8), int(h * 0.2) + 1), int(w * 0.2):max(int(w * 0.8), int(w * 0.2) + 1)]


def auto(L, a, b, around=None, skin=None, found=None):
    """✨ The program finds what is wrong in the area and repairs only that: -> (a, b). Colours that are fine
    (a green lawn, a blue sky) are left alone."""
    from . import colour_extra as CE
    if found is None:
        found = problems(centre(L), centre(a), centre(b)) if min(L.shape) >= 10 else problems(L, a, b)
    if "grey" in found and around is not None:            # no colour at all: the colour of its surroundings
        ta, tb = around
        k = np.clip(0.55 + L / 140.0, 0.5, 1.15)          # (darker = a little less colour)
        w = np.clip((1.5 * GRAY_C - np.hypot(a, b)) / GRAY_C, 0, 1)     # only the colourless pixels
        a, b = a + w * ta * k, b + w * tb * k
    if "red" in found:
        a, b = CE.fix_red(a, b)
    if "greenc" in found:
        a, b = CE.fix_green(a, b)
    if "face" in found:
        try:
            a, b = CE.fix_faces(L, a, b, skin)
        except Exception:       # noqa
            pass
    if "skin" in found:                                   # skin-ish pixels that are not real skin: only those move
        import cv2
        hp = np.degrees(np.arctan2(b, a)) % 360
        C = np.hypot(a, b)
        sk = (hp >= 10) & (hp <= 100) & (C > 8) & (C < 70) & (L > 35)
        if sk.any():
            ma, mb = float(a[sk].mean()), float(b[sk].mean())
            ta, tb = CE.skin_target(ma, mb)
            w = 0.6 * cv2.GaussianBlur(sk.astype(np.float32), (0, 0), 0.8)
            a, b = a + w * (ta - ma), b + w * (tb - mb)
    if "patchy" in found:
        a, b = CE.fix_patchy(L, a, b)
    if "shade" in found:
        a, b = CE.fix_shade(L, a, b)
    return np.asarray(a, np.float32), np.asarray(b, np.float32)


def diagnose(rgb, rect):
    """✨ What Auto finds wrong in the box (plain words, for the window)."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box_px(rect, W, H)
    L, a, b = to_lab(rgb[y0:y1, x0:x1])
    found = problems(centre(L), centre(a), centre(b)) if min(L.shape) >= 10 else problems(L, a, b)
    return ", ".join(WORDS[k] for k in WORDS if k in found) or "nothing clearly wrong - left as it is"


def apply_frame(rgb, fix, box=None):
    """One fix on one frame (uint8 H,W,3) -> new frame. box = the area in pixels (from following) or None."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box or box_px(fix["rect"], W, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return rgb
    crop = rgb[y0:y1, x0:x1]
    L, a, b = to_lab(crop)
    if fix["mode"] == "manual":
        L2, a2, b2 = manual(L, a, b, fix["params"])
    else:
        around = None
        if grey_share(centre(a), centre(b)) > 0.4:
            pad = int(max(x1 - x0, y1 - y0) * 0.4) + 4
            X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
            Lw, aw, bw = to_lab(rgb[Y0:Y1, X0:X1])
            around = surround_colour(Lw, aw, bw, (x0 - X0, y0 - Y0, x1 - X0, y1 - Y0))
        a2, b2 = auto(L, a, b, around)
        L2 = L
    m = feather_mask(y1 - y0, x1 - x0)
    if fix["mode"] == "manual" and fix["params"].get("only_like", True):
        m = m * like_mask(L, a, b)
    out = to_rgb(L * (1 - m) + L2 * m, a * (1 - m) + a2 * m, b * (1 - m) + b2 * m)
    res = rgb.copy()
    res[y0:y1, x0:x1] = out
    return res


# ------------------------------------------------------------------ 🏃 follow the area
class Follower:
    """Finds the marked area again in every next frame (template matching on brightness, near the last place)."""

    def __init__(self, rgb, box):
        self.box = tuple(int(v) for v in box)
        self.tpl = self._gray(rgb, self.box)

    @staticmethod
    def _gray(rgb, box):
        x0, y0, x1, y1 = box
        g = np.asarray(rgb[y0:y1, x0:x1], np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        return g.astype(np.float32)

    def next(self, rgb):
        import cv2
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = self.box
        bw, bh = x1 - x0, y1 - y0
        dx, dy = int(bw * SEARCH) + 4, int(bh * SEARCH) + 4
        X0, Y0, X1, Y1 = max(0, x0 - dx), max(0, y0 - dy), min(W, x1 + dx), min(H, y1 + dy)
        if X1 - X0 < bw or Y1 - Y0 < bh or bw < 4 or bh < 4:
            return self.box
        win = self._gray(rgb, (X0, Y0, X1, Y1))
        r = cv2.matchTemplate(win, self.tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, (px, py) = cv2.minMaxLoc(r)
        if best >= MATCH_OK:
            self.box = (X0 + px, Y0 + py, X0 + px + bw, Y0 + py + bh)
            new = self._gray(rgb, self.box)
            self.tpl = 0.8 * self.tpl + 0.2 * new             # adapts slowly as the thing turns / changes
        return self.box


# ------------------------------------------------------------------ the whole film
def preview(rgb, fixes):
    out = rgb
    for f in fixes:
        out = apply_frame(out, f)
    return out


def apply(video, fixes, log=print, progress=None, stop=None, encoder=None, learn=True, model=""):
    """Every fix on its own time range, in ONE pass over the film; the version before is kept (↶).
    -> number of frames changed."""
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    fixes = [f for f in (fixes or []) if f["t1"] > f["t0"]]
    if not fixes:
        return 0
    info = fio.probe(video)
    fps = float(info.fps or 24.0)
    W, H = info.width - info.width % 2, info.height - info.height % 2
    tmp = os.path.join(FOLDERS["temp"], "area_fix")
    os.makedirs(tmp, exist_ok=True)
    if encoder is None:
        try:
            from . import hardware
            encoder = fio.pick_encoder("auto", W, hardware.detect().encoders)
        except Exception:       # noqa
            encoder = fio.pick_encoder("auto", W, ())
    bitrate = max(4_000_000, int(os.path.getsize(video) * 8 / max(float(info.duration or 1), 1) * 1.1))
    total = max(1, int(float(info.duration or 0) * fps) or int(getattr(info, "frames", 0) or 1))
    tmp_video = os.path.join(tmp, "fixed.video.mkv")
    rd = fio.FrameReader(info, 0, None, size=(W, H))
    wr = fio.AsyncWriter(tmp_video, W, H, info.fps_str, encoder, bitrate)
    ranges = [(int(f["t0"] * fps), int(np.ceil(f["t1"] * fps))) for f in fixes]
    follow = [None] * len(fixes)
    changed, idx, flags = 0, 0, []
    log(f"🖌 Fixing the colours of {len(fixes)} area(s) in {os.path.basename(video)}…")
    try:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            batch = rd.read(24)
            if batch is None:
                break
            out = []
            for fr in batch:
                hit = False
                for k, (f0, f1) in enumerate(ranges):
                    if f0 <= idx < f1:
                        f = fixes[k]
                        box = None
                        if f["follow"]:
                            if follow[k] is None:
                                follow[k] = Follower(fr, box_px(f["rect"], W, H))
                            else:
                                follow[k].next(fr)
                            box = follow[k].box
                        fr = apply_frame(fr, f, box)
                        hit = True
                    elif idx >= f1:
                        follow[k] = None
                changed += hit
                flags.append(hit)
                out.append(fr)
                idx += 1
            wr.write(np.stack(out))
            if progress:
                progress(stage="🖌 Fixing the colours of the areas", fraction=min(0.99, idx / total))
        wr.close()
    except BaseException:
        wr.abort()
        raise
    finally:
        rd.close()
    tmp_out = os.path.join(tmp, "fixed" + os.path.splitext(video)[1])
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", tmp_video, "-i", video, "-map", "0:v:0",
                 "-map", "1:a?", "-map", "1:s?", "-map_chapters", "1", "-c", "copy", tmp_out])
    if r.returncode != 0:
        raise RuntimeError("Could not rebuild the video: " + (r.stderr or "")[-300:])
    from .versions import replace_keeping
    replace_keeping(tmp_out, video, "🖌 area colours fixed", log=log)
    for p in os.listdir(tmp):
        try:
            os.remove(os.path.join(tmp, p))
        except OSError:
            pass
    log(f"🖌 {len(fixes)} area fix(es) done - {changed} frame(s) changed. The video as it was before is kept "
        "(↶ Previous versions).")
    if learn and changed:
        try:                                           # 📚 the fixes you made teach Claude Colorizer AI
            from . import learn_colour as LC
            n_auto = sum(1 for f in fixes if f["mode"] == "auto")
            LC.remember_area_fixes(model, len(fixes) - n_auto, n_auto)
            LC.learn_repaired(video, {"flags": flags, "fps": fps}, log=log, n=12)
        except Exception as e:      # noqa
            log(f"📚 area-fix learning skipped ({type(e).__name__})")
    return changed
