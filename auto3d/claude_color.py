# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🤖 Claude Colorizer AI - this program's own colorizer, built on top of the free colour models.

It is not a newly trained neural network (that would need millions of pictures and weeks of GPU time).
It is a decision system that runs several free colour AIs on every frame and combines what they
say, pixel by pixel, the way an expert would compare several opinions:

 1. Opinions   - DDColor Tiny, DDColor Artistic (GPU with 6 GB+) and DeOldify Artistic each colour the frame.
 2. Agreement  - per pixel, models that agree with the others count more; a single model inventing a
                 colour on its own is outvoted. Where they all disagree the colour is kept calmer.
 3. Real colour strength - plain averaging washes colour out; the blend gets back the colour
                 strength the models agree on.
 4. Realism    - colours real photos never have are held back: no purple/magenta skin, no glowing
                 shadows or highlights (colour limit by brightness, like real film and camera sensors).
 5. People     - faces are found (YuNet). Skin gets realistic tones; when you add example photos of
                 people, the skin tones are learned from the faces in those photos.
 6. Objects    - from example photos of objects and places (clothing, cars, rooms, sky, trees, streets)
                 it learns which colours appear at each brightness, texture and height in the picture,
                 and uses that where the models are unsure.
 7. Clean edges - the colour is snapped to the edges of the black & white picture (edge-aware filter),
                 so colours do not bleed over outlines.
Temporal steadiness, scene-cut resets, styles and colour profiles (Reference Image) work on top, as usual.

Example photos: models/colorize/claude_examples/people, .../objects and .../Places and Landscapes (JPG / PNG / WEBP).
Photos you add are only read on this PC to learn colour statistics; they are never uploaded."""
import glob
import json
import threading
import os

import numpy as np

from .config import FOLDERS

NAME = "🤖 Claude Colorizer AI (most realistic)"
EX_DIR = os.path.join(FOLDERS["models"], "colorize", "claude_examples")
PEOPLE_DIR = os.path.join(EX_DIR, "people")
OBJECTS_DIR = os.path.join(EX_DIR, "objects")
PLACES_DIR = os.path.join(EX_DIR, "Places and Landscapes")     # 🏞 landscapes, towns, streets, rooms
ANIMALS_DIR = os.path.join(EX_DIR, "Animals")                     # 🐾 animals of every kind and sea life
PRIOR_FILE = os.path.join(EX_DIR, "_learned.npz")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

# (model, trust, min GPU GB, max GPU GB) - trust = how much its opinion counts before agreement is checked.
# 10 GB+ GPUs use the photo-realistic DDColor-L instead of the more stylised Artistic model.
MEMBERS = [("DDColor Tiny (recommended)", 1.0, 0, 999),
           ("DDColor-L (large, most photo-realistic)", 1.2, 10, 999),
           ("DDColor Artistic (large, richer colours)", 1.1, 6, 10),
           ("DeOldify Artistic (classic, warm)", 0.85, 0, 999)]

L_BINS, T_BINS, Y_BINS = 10, 3, 3
SKIN_DEFAULT = (14.0, 18.0)          # typical real skin in CIELab (a, b) - used until people photos are added


# ---------------------------------------------------------------- small image helpers (numpy)
def box(x, r):
    """Mean filter of radius r over the last two axes (edge padded, any leading axes)."""
    pad = [(0, 0)] * (x.ndim - 2) + [(r + 1, r), (r + 1, r)]
    c = np.pad(x, pad, mode="edge").cumsum(-1).cumsum(-2)
    k = 2 * r + 1
    s = c[..., k:, k:] - c[..., :-k, k:] - c[..., k:, :-k] + c[..., :-k, :-k]
    return s / float(k * k)


def guided(I, p, r=4, eps=2e-3):
    """Edge-aware filter: p (C,H,W) follows the edges of guide I (H,W, 0..1)."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def rgb_to_lab(rgb):
    """rgb (...,3) 0..1 sRGB -> CIELab (D65), L 0..100."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def chroma_limit(L):
    """Most colourful a real photo gets at brightness L (very dark/bright areas are nearly grey)."""
    return 6.0 + 64.0 * np.sin(np.pi * np.clip(L, 0, 100) / 100.0) ** 0.9


def hue_deg(a, b):
    return np.degrees(np.arctan2(b, a)) % 360


def skin_like(a, b):
    """0..1: how much (a, b) looks like real human skin (any skin colour)."""
    h, C = hue_deg(a, b), np.hypot(a, b)
    hs = np.clip(1 - np.abs(h - 52) / 32, 0, 1)
    cs = np.clip((C - 5) / 8, 0, 1) * np.clip((55 - C) / 15, 0, 1)
    return hs * cs


def implausible(a, b):
    """1 where colour is purple/magenta and strong - very rare in real photos of people and objects."""
    h, C = hue_deg(a, b), np.hypot(a, b)
    return ((h > 285) & (h < 345) & (C > 22)).astype(np.float32)


def texture(L, r=3):
    return np.sqrt(np.maximum(box(L * L, r) - box(L, r) ** 2, 0))


def _bins(L, T, H):
    lb = np.clip((L / 100.0 * L_BINS).astype(int), 0, L_BINS - 1)
    tb = np.digitize(T, [2.0, 6.0])
    yb = np.clip((np.arange(H)[:, None] * Y_BINS // H).astype(int), 0, Y_BINS - 1) * np.ones_like(lb)
    return lb, tb, yb


# ---------------------------------------------------------------- faces (YuNet)
class Faces:
    def __init__(self, log=print):
        self.det = None
        try:
            import cv2
            from .facerestore import _yunet_path
            self.cv2 = cv2
            from . import colorize as _cz
            from .facerestore import FACE_DIR, YUNET
            p = os.path.join(FACE_DIR, YUNET)
            if not _cz.allow_download() and not os.path.exists(p):     # never downloaded while colorizing
                raise FileNotFoundError("face finder not installed (run download_models.bat)")
            self.det = cv2.FaceDetectorYN.create(_yunet_path(log), "", (320, 320), 0.7, 0.3, 50)
        except Exception as e:      # noqa
            log(f"  Claude Colorizer: face finder not available ({type(e).__name__}) - skin uses colour cues only")

    def find(self, gray_u8):
        """gray (H,W) uint8 -> list of (5,2) landmark arrays (eyes, nose, mouth corners) in pixels."""
        if self.det is None:
            return []
        cv2 = self.cv2
        h, w = gray_u8.shape
        sc = min(1.0, 640.0 / max(h, w))
        img = cv2.resize(gray_u8, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else gray_u8
        bgr = np.ascontiguousarray(np.repeat(img[..., None], 3, 2))
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        try:
            _, f = self.det.detect(bgr)
        except Exception:
            return []
        return [] if f is None else [x[4:14].reshape(5, 2) / sc for x in f if x[2] / sc >= 24]


def face_mask(lms, H, W, sx=1.0, sy=1.0):
    """Soft mask (H,W) of the skin area of each face (forehead, cheeks, chin - an oval around the landmarks)."""
    m = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for lm in lms:
        p = lm * np.array([sx, sy], np.float32)
        eye_c, mouth_c = p[:2].mean(0), p[3:5].mean(0)
        eye_d = max(2.0, float(np.linalg.norm(p[0] - p[1])))
        c = (eye_c + mouth_c) / 2 - (mouth_c - eye_c) * 0.15
        rx, ry = eye_d * 1.05, max(eye_d, float(np.linalg.norm(mouth_c - eye_c))) * 1.35
        d = ((xx - c[0]) / rx) ** 2 + ((yy - c[1]) / ry) ** 2
        m = np.maximum(m, np.clip((1.15 - d) / 0.3, 0, 1))
    return m


# ---------------------------------------------------------------- 🧩 segmentation while learning
SEG_CACHE = os.path.join(EX_DIR, "_seg_stats.npz")


def _seg_for_learning(log):
    """The segmenter for learning - only on an NVIDIA card (on the CPU it would be far too slow)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        from . import seg
        return seg.get("cuda", log)
    except Exception:      # noqa
        return None


def _load_seg_cache():
    try:
        d = np.load(SEG_CACHE, allow_pickle=False)
        keys = [str(k) for k in d["keys"]]
        return dict(zip(keys, d["stats"]))
    except Exception:      # noqa
        return {}


def _save_seg_cache(cache):
    try:
        keys = list(cache)
        if not keys:
            return
        np.savez(SEG_CACHE, keys=np.array(keys), stats=np.stack([cache[k] for k in keys]).astype(np.float32))
    except Exception:      # noqa
        pass


# ---------------------------------------------------------------- learning from example photos
MAX_LEARN = 10000            # photos per folder (People / Objects / Places and each AI subfolder) it learns from


def example_photos():
    os.makedirs(PEOPLE_DIR, exist_ok=True)
    os.makedirs(OBJECTS_DIR, exist_ok=True)
    os.makedirs(PLACES_DIR, exist_ok=True)
    os.makedirs(ANIMALS_DIR, exist_ok=True)

    def pick(top):                      # up to 10000 from EVERY folder - People, AI faces, AI clothing, AI places …
        out = []
        for root, dirs, files in os.walk(top):
            dirs.sort()
            out += sorted(os.path.join(root, f) for f in files if f.lower().endswith(IMG_EXT))[:MAX_LEARN]
        return out
    people, objects = pick(PEOPLE_DIR), pick(OBJECTS_DIR)
    objects += pick(PLACES_DIR)     # 🏞 places and landscapes: learned like objects - sky, plants, water, buildings…
    objects += pick(ANIMALS_DIR)    # 🐾 animals and sea life: fur, feathers, scales, water
    try:        # your colour-profile reference pictures are good examples too
        from .color_profiles import PROFILE_DIR
        objects += sorted(glob.glob(os.path.join(PROFILE_DIR, "*", "reference.png")))[:20]
    except Exception:
        pass
    return people, objects


def _signature(paths):
    return json.dumps([[p, os.path.getmtime(p), os.path.getsize(p)] for p in paths if os.path.exists(p)])


class Learned:
    """Colour statistics learned from example photos.
    objects: per (brightness, texture, height) bin the typical colour; people: skin colour per brightness."""

    def __init__(self):
        self.obj_sum = np.zeros((L_BINS, T_BINS, Y_BINS, 3), np.float64)    # sum a, sum b, sum chroma
        self.obj_n = np.zeros((L_BINS, T_BINS, Y_BINS), np.float64)
        self.skin_sum = np.zeros((L_BINS, 2), np.float64)
        self.skin_n = np.zeros(L_BINS, np.float64)
        from .seg import G
        self.grp = np.zeros((G, L_BINS, 4), np.float64)     # 🧩 per kind of thing: sum a, b, chroma, count
        self.photos = (0, 0)

    @staticmethod
    def _load(path, max_side=512):
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            s = max_side / max(im.size)
            if s < 1:
                im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
            return np.asarray(im, np.float32) / 255.0

    def add_objects(self, rgb):
        lab = rgb_to_lab(rgb)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        H = L.shape[0]
        lb, tb, yb = _bins(L, texture(L), H)
        idx = (lb * T_BINS + tb) * Y_BINS + yb
        n = L_BINS * T_BINS * Y_BINS
        for k, v in enumerate((a, b, np.hypot(a, b))):
            self.obj_sum[..., k] += np.bincount(idx.ravel(), v.ravel(), n).reshape(L_BINS, T_BINS, Y_BINS)
        self.obj_n += np.bincount(idx.ravel(), None, n).reshape(L_BINS, T_BINS, Y_BINS)

    def add_people(self, rgb, faces, known_face=False):
        """known_face: an AI face photo - it is a close-up portrait, so when the face finder can't see the face
        (side profiles, strong angles) the skin is taken from the face area in the middle of the picture."""
        lab = rgb_to_lab(rgb)
        H, W = lab.shape[:2]
        gray = (np.clip(lab[..., 0] / 100, 0, 1) * 255).astype(np.uint8)
        lms = faces.find(gray) if faces is not None else []
        if not lms and known_face:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = ((xx - W * 0.5) / (W * 0.30)) ** 2 + ((yy - H * 0.45) / (H * 0.36)) ** 2
            m = (d < 1.0) & (skin_like(lab[..., 1], lab[..., 2]) > 0.35)
            if m.mean() > 0.04:                 # enough skin in the portrait area
                self._add_skin(lab, m)
                self.add_objects(rgb)
                return True
        if not lms:
            self.add_objects(rgb)             # no face found: still useful for clothing / places
            return False
        m = face_mask(lms, H, W) > 0.6
        self._add_skin(lab, m)
        self.add_objects(rgb)
        return True

    @staticmethod
    def group_stats(lab, gmap):
        """🧩 one photo's colours per kind of thing and brightness -> (G, L_BINS, 4) sums."""
        from .seg import G
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        gm = np.asarray(gmap)
        if gm.shape != L.shape:
            import cv2
            gm = cv2.resize(gm.astype(np.uint8), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_NEAREST)
        keep = (gm > 0) & (gm != 9)            # not "other", not "person" (faces and clothing are handled apart)
        lb = np.clip((L / 100.0 * L_BINS).astype(int), 0, L_BINS - 1)
        idx = (gm.astype(int) * L_BINS + lb)[keep]
        n = G * L_BINS
        out = np.zeros((G, L_BINS, 4), np.float64)
        for k, v in enumerate((a[keep], b[keep], np.hypot(a, b)[keep])):
            out[..., k] = np.bincount(idx, v, n).reshape(G, L_BINS)
        out[..., 3] = np.bincount(idx, None, n).reshape(G, L_BINS)
        return out

    def groups_at(self, L, gmap):
        """🧩 -> typical colour ab (2,H,W) of each pixel's kind of thing at its brightness, and how sure (H,W)."""
        if self.grp[..., 3].sum() < 1 or gmap is None:
            return None, None
        lb = np.clip((L / 100.0 * L_BINS).astype(int), 0, L_BINS - 1)
        gm = np.asarray(gmap).astype(int)
        s = self.grp[gm, lb]
        n = s[..., 3]
        mean_ab = s[..., :2] / np.maximum(n, 1)[..., None]
        mean_c = s[..., 2] / np.maximum(n, 1)
        coherent = np.hypot(mean_ab[..., 0], mean_ab[..., 1]) / np.maximum(mean_c, 1e-3)
        conf = np.clip(n / 800.0, 0, 1) * np.clip(coherent, 0, 1) * (gm > 0) * (gm != 9)
        return np.moveaxis(mean_ab, -1, 0).astype(np.float32), conf.astype(np.float32)

    def _add_skin(self, lab, m):
        L, a, b = lab[..., 0][m], lab[..., 1][m], lab[..., 2][m]
        keep = skin_like(a, b) > 0.2           # drop glasses, beards, hair, shadows of other colours
        L, a, b = L[keep], a[keep], b[keep]
        lb = np.clip((L / 100.0 * L_BINS).astype(int), 0, L_BINS - 1)
        self.skin_sum[:, 0] += np.bincount(lb, a, L_BINS)
        self.skin_sum[:, 1] += np.bincount(lb, b, L_BINS)
        self.skin_n += np.bincount(lb, None, L_BINS)

    def learn(self, people, objects, log=print):
        """Learn from colour photos only - black & white, sepia and monochrome pictures are skipped."""
        from .example_download import is_colour, is_photo, is_sharp
        from PIL import Image as _Im
        faces = Faces(log) if people else None
        found, used_p, used_o, skipped = 0, 0, 0, 0

        from .ai_examples import is_generated
        from .example_download import is_colour_loose, is_photo_loose, is_sharp_loose
        from .example_import import is_user_import

        def colour(img, path=""):
            im = _Im.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
            if is_generated(path):          # 🎨 photo-realistic AI photos made on purpose: only colour is checked
                return is_colour(im)
            if is_user_import(path):        # 📥 the user's own photos: gentle checks (studio portraits pass)
                return is_colour_loose(im) and is_photo_loose(im) and is_sharp_loose(im)
            return is_colour(im) and is_photo(im) and is_sharp(im)   # real, in-focus colour photos only
        def prep(p):                    # read + check on several CPU cores at once (decoding is the slow part)
            try:
                img = self._load(p)
                return p, (img if colour(img, p) else None), None
            except Exception as e:      # noqa
                return p, None, e
        total, done = len(people) + len(objects), 0
        segm, cache, new_cache = _seg_for_learning(log), _load_seg_cache(), {}

        def groups(p, img):              # 🧩 what things are in this photo (remembered per photo: quick next time)
            try:
                key = f"{p}|{os.path.getmtime(p)}|{os.path.getsize(p)}"
            except OSError:
                return
            st = cache.get(key)
            if st is None and segm is not None:
                try:
                    lab = rgb_to_lab(img)
                    gray = (np.clip(lab[..., 0] / 100, 0, 1) * 255).astype(np.uint8)
                    st = self.group_stats(lab, segm.groups(gray, 128))
                except Exception:      # noqa
                    st = None
            if st is not None:
                self.grp += st
                new_cache[key] = st
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) // 2))) as pool:
            for kind, paths in (("people", people), ("objects", objects)):
                for p, img, err in pool.map(prep, paths):
                    done += 1
                    if total >= 1000 and done % 500 == 0:
                        log(f"  Claude Colorizer AI learning: {done} / {total} photos…")
                    if err is not None:
                        log(f"  skipped {os.path.basename(p)} ({type(err).__name__})")
                        continue
                    if img is None:
                        skipped += 1
                        continue
                    if kind == "people":
                        found += bool(self.add_people(img, faces,
                                                      known_face=os.path.basename(p).lower().startswith("ai_face_")))
                        used_p += 1
                    else:
                        self.add_objects(img)
                        used_o += 1
                    groups(p, img)
        self.photos = (self.photos[0] + used_p, self.photos[1] + used_o)     # adds to what was learned before
        if new_cache:
            _save_seg_cache({**cache, **new_cache} if len(new_cache) < len(people) + len(objects) else new_cache)
        if self.grp[..., 3].sum() > 0:
            from .seg import GROUPS
            kinds = int((self.grp[..., 3].sum(1)[1:] > 1000).sum())
            log(f"  🧩 learned the real colours of {kinds} kinds of things (sky, plants, water, buildings …) "
                f"of {len(GROUPS) - 2}")
        log(f"  Claude Colorizer learned from {used_p} people photo(s) ({found} with faces found) "
            f"and {used_o} object/place photo(s)"
            + (f"; {skipped} picture(s) skipped because they are not real, in-focus colour photos." if skipped else "."))
        return self

    def save(self, sig):
        self.sig = sig
        np.savez(PRIOR_FILE, obj_sum=self.obj_sum, obj_n=self.obj_n, skin_sum=self.skin_sum, skin_n=self.skin_n,
                 grp=self.grp, photos=np.array(self.photos), sig=np.array(sig))

    @classmethod
    def load(cls, sig, any_sig=False):
        """What was learned before - only if it was learned from exactly these photos (any_sig: from any)."""
        try:
            d = np.load(PRIOR_FILE)
            if not any_sig and str(d["sig"]) != sig:
                return None
            x = cls()
            x.obj_sum, x.obj_n, x.skin_sum, x.skin_n = d["obj_sum"], d["obj_n"], d["skin_sum"], d["skin_n"]
            x.photos = tuple(int(v) for v in d["photos"])
            if "grp" in d and d["grp"].shape == x.grp.shape:
                x.grp = d["grp"]
            x.sig = str(d["sig"])
            return x
        except Exception:
            return None

    # ---- use
    def objects_at(self, L, T):
        """-> typical colour ab (2,H,W) at each pixel and how sure the examples are (H,W, 0..1)."""
        if self.obj_n.sum() < 1:
            return None, None
        lb, tb, yb = _bins(L, T, L.shape[0])
        n = self.obj_n[lb, tb, yb]
        s = self.obj_sum[lb, tb, yb]
        mean_ab = s[..., :2] / np.maximum(n, 1)[..., None]
        mean_c = s[..., 2] / np.maximum(n, 1)
        coherent = np.hypot(mean_ab[..., 0], mean_ab[..., 1]) / np.maximum(mean_c, 1e-3)   # 1 = examples agree
        conf = np.clip(n / 1500.0, 0, 1) * np.clip(coherent, 0, 1)
        return np.moveaxis(mean_ab, -1, 0).astype(np.float32), conf.astype(np.float32)

    def skin_at(self, L):
        lb = np.clip((L / 100.0 * L_BINS).astype(int), 0, L_BINS - 1)
        n = self.skin_n[lb]
        learned = self.skin_sum[lb] / np.maximum(n, 1)[..., None]
        w = np.clip(n / 400.0, 0, 1)[..., None]
        default = np.array(SKIN_DEFAULT, np.float32) * np.clip(0.55 + L[..., None] / 140.0, 0.6, 1.1)
        return np.moveaxis(w * learned + (1 - w) * default, -1, 0).astype(np.float32)


_LEARN_LOCK = threading.Lock()
_RUN = {"full": False}          # 🤖 learned from ALL example photos in this run of the program yet?


def learning_now():
    return _LEARN_LOCK.locked()


def learned_examples(log=print):
    """The example-photo statistics. The first time in each run of the program Claude Colorizer AI learns from
    ALL photos in the People and Objects folders (started in the background when the program opens); after that,
    photos added during the run (e.g. a batch of AI photos) are learned on top, and removed ones cause a full
    re-learn."""
    if _LEARN_LOCK.locked():
        log("  Claude Colorizer AI is still learning from the example photos - waiting for it to finish…")
    with _LEARN_LOCK:
        x = _learned_examples(log)
        try:                               # 🗜 learn, then let go: AI-created photos always, the rest if switched on
            from . import photo_absorb
            people, objects = example_photos()
            if (people or objects) and getattr(x, "sig", None) == _signature(people + objects):
                x = photo_absorb.absorb(x, people, objects, log, only_ai=not photo_absorb.is_on())
        except Exception as e:      # noqa
            log(f"  🗜 learned photos not removed ({type(e).__name__})")
    try:                                   # 🌐 + what was learned from web photos (kept apart, added here)
        from .web_learn import knowledge
        w = knowledge()
    except Exception:       # noqa
        w = None
    if w is None:
        return x
    m = Learned()
    for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
        setattr(m, f, getattr(x, f) + getattr(w, f))
    m.photos = (x.photos[0] + w.photos[0], x.photos[1] + w.photos[1])
    m.web_photos = sum(w.photos)
    if hasattr(x, "sig"):
        m.sig = x.sig
    log(f"  🌐 + what Claude Colorizer AI learned from {sum(w.photos)} web photos.")
    return m


def _learned_examples(log=print):
    try:        # pictures dropped in the main examples folder are sorted into people / objects first
        from .example_sort import sort_examples
        sort_examples(log=log, recheck=False)
    except Exception as e:      # noqa
        log(f"  Photo sorter: {type(e).__name__}")
    people, objects = example_photos()
    sig = _signature(people + objects)
    if not _RUN["full"]:                 # first time in this run: learn from every photo again
        x = Learned()
        if people or objects:
            log(f"  🤖 Claude Colorizer AI: learning from all {len(people) + len(objects)} example photo(s) "
                f"({len(people)} people, {len(objects)} objects)…")
            x.learn(people, objects, log)
        try:
            x.save(sig)
        except Exception:
            pass
        _RUN["full"] = True
        return x
    x = Learned.load(sig)
    if x is not None:
        if sum(x.photos):
            log(f"  Claude Colorizer: using what it learned from {x.photos[0]} people and {x.photos[1]} "
                "object/place photos.")
        return x
    # photos were only ADDED since last time (e.g. a new batch of AI photos): learn just the new ones and add them
    # to what was learned before - with up to 10000 photos per folder, relearning everything would take long
    old = Learned.load(sig, any_sig=True)
    try:
        before = {tuple(e) for e in json.loads(old.sig)} if old is not None else None
    except Exception:
        before = None
    now = {tuple(e) for e in json.loads(sig)}
    if before and before <= now and sum(old.photos):
        new = {e[0] for e in now - before}
        new_p, new_o = [p for p in people if p in new], [p for p in objects if p in new]
        log(f"  Claude Colorizer: learning colours from {len(new)} new example photo(s) "
            f"(already learned from {sum(old.photos)})...")
        old.learn(new_p, new_o, log)
        try:
            old.save(sig)
        except Exception:
            pass
        return old
    x = Learned()
    if people or objects:
        log(f"  Claude Colorizer: learning colours from {len(people) + len(objects)} example photo(s)...")
        x.learn(people, objects, log)
    try:
        x.save(sig)
    except Exception:
        pass
    return x


# ---------------------------------------------------------------- the decision step
def fuse(abs_, trust, L, learned=None, face_m=None, prior=0.45, calm=0.2, edge=1 / 128, limit=1.0, seg=None,
         segw=0.5, skin_w=0.65):
    """abs_ (K,2,H,W) the models' colours, trust (K,), L (H,W) 0..100 brightness,
    face_m (H,W) 0..1 skin area of faces, prior = how strongly the learned example colours are used where the
    models are unsure, calm = how much unsure colours are calmed, edge = size of the colour-follows-edges filter
    (fraction of the picture; 0 = off), limit = real-photo colour limit (1 = normal, larger = looser, 0 = off).
    seg (H,W) 🧩 kind-of-thing ids, segw = how strongly each kind's real colours are used.
    prior / calm / edge / limit / segw are tuned by the 📊 colour benchmark. -> (ab (2,H,W), confidence (H,W))."""
    abs_ = abs_.astype(np.float32)
    K = abs_.shape[0]
    a, b = abs_[:, 0], abs_[:, 1]
    med = np.median(abs_, 0)
    d2 = ((abs_ - med[None]) ** 2).sum(1)                              # how far each model is from the others
    w = np.asarray(trust, np.float32)[:, None, None] * np.exp(-d2 / (2 * 14.0 ** 2))
    w = w * (1 - 0.6 * implausible(a, b))                                # unreal colours count less
    sk_cons = skin_like(med[0], med[1])
    w = w * (1 + 0.5 * skin_like(a, b) * sk_cons)                      # agree on skin: trust skin-coloured opinions
    if face_m is not None:
        w = w * (1 + 1.0 * face_m[None] * skin_like(a, b))
    W = w.sum(0) + 1e-6
    f = (w[:, None] * abs_).sum(0) / W
    # averaging opinions loses colour strength; restore the strength the models agree on
    c_target = (w * np.hypot(a, b)).sum(0) / W
    c_now = np.hypot(f[0], f[1])
    f = f * np.clip(c_target / (c_now + 1e-3), 1.0, 1.6)[None]
    spread = np.sqrt((w * d2).sum(0) / W)
    conf = np.exp(-spread / 18.0) if K > 1 else np.ones_like(L)
    if learned is not None:                                             # example photos: where models are unsure
        pab, pconf = learned.objects_at(L, texture(L))
        if pab is not None:
            s = (prior * pconf * (1 - conf))[None]
            f = f * (1 - s) + pab * s
    if learned is not None and seg is not None and segw > 0:           # 🧩 the real colours of each kind of thing
        gab, gconf = learned.groups_at(L, seg)
        if gab is not None:
            s = (segw * gconf * (0.35 + 0.65 * (1 - conf)))[None]       # strongest where the models are unsure
            f = f * (1 - s) + gab * s
    if face_m is not None and face_m.max() > 0:                         # people: realistic skin on faces
        skin = learned.skin_at(L) if learned is not None else \
            np.moveaxis(np.array(SKIN_DEFAULT, np.float32) * np.clip(0.55 + L[..., None] / 140.0, 0.6, 1.1), -1, 0)
        s = (face_m * (skin_w - 0.35 * skin_like(f[0], f[1])))[None]     # already good skin: gentle touch
        f = f * (1 - s) + skin * s
    f = f * (1.0 - calm + calm * conf)[None]                             # unsure everywhere: calmer colour
    if limit > 0:
        C = np.hypot(f[0], f[1])
        f = f * np.minimum(1.0, limit * chroma_limit(L) / (C + 1e-3))[None]   # real-photo colour limit
    r = int(round(L.shape[0] * edge))
    if r >= 1:
        f = guided(np.clip(L / 100.0, 0, 1).astype(np.float32), f, r=r, eps=2e-3)   # colour follows edges
    return f.astype(np.float32), conf.astype(np.float32)


# ---------------------------------------------------------------- 🧱 object colour memory
class ObjectMemory:
    """🧱 The same kind of thing keeps the same colour through the whole film.

    Colour models guess every frame on its own, so the same wall, lawn, road or room can come out a slightly
    different colour each time it is seen - even 40 minutes later in the same set. Where the models AGREE, the
    colour of each kind of thing (🧩 scene segmentation: building, indoor, plants, road …) at each brightness is
    remembered for the whole film; where they are UNSURE, that remembered colour is used. People (skin and
    clothing - 👤 person memory does those) and the sky (it changes with the time of day) are left alone."""
    SKIP = (0, 1, 9)              # other, sky, person
    SURE = 0.6                    # confidence needed to learn from a pixel
    WEIGHT = 0.35                 # how strongly the memory is used where the models are unsure
    FULL = 4000.0                 # pixels seen before the memory is used at full weight
    CAP = 200000.0                # older sightings slowly fade (the film can move to a new place)

    def __init__(self, groups=32, bins=None):
        import threading
        self.bins = bins or L_BINS
        self.sum = np.zeros((groups, self.bins, 3), np.float64)
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            self.sum[:] = 0

    def apply(self, f, conf, L, seg):
        gm = np.clip(np.asarray(seg).astype(int), 0, self.sum.shape[0] - 1)
        lb = np.clip((np.asarray(L) / 100.0 * self.bins).astype(int), 0, self.bins - 1)
        ok = np.ones(gm.shape, bool)
        for g in self.SKIP:
            ok &= gm != g
        with self.lock:
            s = self.sum[gm, lb]
        n = s[..., 2]
        mean = np.moveaxis(s[..., :2] / np.maximum(n, 1)[..., None], -1, 0).astype(np.float32)
        k = (self.WEIGHT * np.clip(n / self.FULL, 0, 1) * (1 - conf) * ok).astype(np.float32)[None]
        out = f * (1 - k) + mean * k
        sure = ok & (conf > self.SURE)
        if sure.any():
            idx = gm[sure] * self.bins + lb[sure]
            m = self.sum.shape[0] * self.bins
            add = np.stack([np.bincount(idx, f[0][sure], m), np.bincount(idx, f[1][sure], m),
                            np.bincount(idx, None, m)], -1).reshape(self.sum.shape)
            with self.lock:
                self.sum += add
                big = self.sum[..., 2] > self.CAP
                if big.any():
                    self.sum[big] *= (self.CAP / self.sum[big][:, 2])[:, None]
        return out.astype(np.float32)


# ---------------------------------------------------------------- speed
class _Pending:
    """A batch being combined on the CPU cores; result() waits for it (once)."""

    def __init__(self, owner, get, device):
        self.owner, self.get, self.device, self.value = owner, get, device, None

    def result(self):
        if self.value is None:
            import torch
            done = self.get()
            self.owner.faces_found += sum(d[1] for d in done)
            self.unsure = [d[2] if len(d) > 2 else None for d in done]       # 🎯 how much the models disagreed
            self.conf = [d[3] if len(d) > 3 else None for d in done]         # per pixel (for steadier colour)
            self.value = torch.from_numpy(np.stack([d[0] for d in done])).to(self.device)
        return self.value


def cpu_workers():
    """CPU cores for the combining step: all but one (that one keeps Windows, video reading and writing
    smooth), at most 16. ALLINONE_CPU_CORES=n overrides it."""
    try:
        n = int(os.environ.get("ALLINONE_CPU_CORES", "0"))
    except ValueError:
        n = 0
    if n <= 0:
        n = (os.cpu_count() or 4) - 1
    return max(1, min(16, n))


def batch_for_vram(vram_gb):
    """Frames sent to the graphics card at once: bigger cards get bigger batches (more work in parallel)."""
    v = float(vram_gb or 0)
    return 12 if v >= 16 else 8 if v >= 10 else 6 if v >= 6 else 4


# ---------------------------------------------------------------- the colorizer
class ClaudeColorizer:
    def __init__(self, vram_gb, log, make_member):
        self.log = log
        self.members = []
        for name, trust, need, upto in MEMBERS:
            if vram_gb < need or vram_gb >= upto:
                continue
            try:
                self.members.append((make_member(name), trust))
                log(f"  Claude Colorizer: {name} ready")
            except Exception as e:      # noqa
                log(f"  Claude Colorizer: {name} not used ({type(e).__name__}: {str(e)[:80]})")
        if not self.members:
            raise RuntimeError("No colour model could be loaded for Claude Colorizer AI")
        self.trust = np.array([t for _, t in self.members], np.float32)
        self.prior, self.calm, self.edge, self.limit, self.segw = 0.45, 0.2, 1 / 128, 1.0, 0.5
        try:                              # 📊 the colour benchmark's tuned settings, if it has been run
            from .colour_bench import tuned
            tt, self.prior, self.calm, self.edge, self.limit, self.segw = tuned()
            if tt:
                names = [getattr(getattr(m, "s", None), "model", "") for m, _ in self.members]
                self.trust = np.array([float(tt.get(n, t)) for n, t in zip(names, self.trust)], np.float32)
                log("  📊 using the colour benchmark's tuned settings")
        except Exception:
            pass
        # ⚡ Fast mode uses the fast DDColor Tiny member on its own between key frames
        self.tiny = next((k for k, (m, _) in enumerate(self.members)
                          if getattr(getattr(m, "s", None), "model", "").startswith("DDColor Tiny")), None)
        self.learned = learned_examples(log)
        self.seg = _seg_for_learning(log) if self.learned.grp[..., 3].sum() > 0 else None   # 🧩
        self.faces = Faces(log)
        self.faces_found = 0
        self.objects = ObjectMemory()                         # 🧱 film-wide colour of each kind of thing
        # ⚡ speed: the combining step (faces, fusion, edge filter) runs on every CPU core at once - one frame
        # per core - and the graphics card gets bigger batches of frames when it has the memory for them
        self.workers = cpu_workers()
        self.batch = batch_for_vram(vram_gb)
        self.parallel_models = float(vram_gb or 0) >= 10
        self._pool = self._gpool = None
        self._tls = __import__("threading").local()          # one face finder per worker thread
        log(f"🤖 Claude Colorizer AI: {len(self.members)} colour model(s) combined, realism rules, "
            f"face-aware skin{', learned example photos' if sum(self.learned.photos) else ''}.")
        log(f"  ⚡ using {self.workers} CPU core(s) side by side and {self.batch} frames per graphics-card batch "
            f"({vram_gb:.0f} GB graphics memory)"
            + (f"; the {len(self.members)} colour models run at the same time" if self.parallel_models else ""))

    def _faces(self):
        f = getattr(self._tls, "faces", None)
        if f is None:                     # OpenCV's face finder is not safe to share between threads
            f = self.faces if self._pool is None else Faces(lambda m: None)
            self._tls.faces = f
        return f

    def gpu_pool(self):
        """Threads that run the colour models side by side (10 GB+ graphics cards: they all fit at once)."""
        if not self.parallel_models or len(self.members) < 2:
            return None
        if self._gpool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._gpool = ThreadPoolExecutor(len(self.members), thread_name_prefix="claude-gpu")
        return self._gpool

    def pool(self):
        if self._pool is None:              # even 1 worker runs beside the graphics card
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="claude-fuse")
        return self._pool

    def predict_start(self, gray_small, device, src=None):
        """Graphics-card part now (every colour model on the batch); the combining part is handed to the CPU
        cores and runs in the background. Returns a handle - .result() gives ab (B,2,S,S) torch.
        So the next batch can already go through the graphics card while this one is being combined."""
        import torch
        import torch.nn.functional as F
        S = gray_small.shape[-1]

        def member(m):
            g = gray_small if m.size == S else F.interpolate(gray_small.float(), size=(m.size, m.size),
                                                              mode="bilinear", align_corners=False)
            ab = m._predict_ab(g).float()
            if ab.shape[-1] != S or ab.shape[-2] != S:
                ab = F.interpolate(ab, size=(S, S), mode="bilinear", align_corners=False)
            return ab.cpu().numpy()
        gpool = self.gpu_pool()
        if gpool is not None:            # every colour model at the same time - the graphics card overlaps them
            outs = [f.result() for f in [gpool.submit(member, m) for m, _ in self.members]]
        else:
            outs = [member(m) for m, _ in self.members]
        A = np.stack(outs, 1)                                     # (B,K,2,S,S)
        gms = None
        if getattr(self, "seg", None) is not None:                # 🧩 what things are, on the graphics card
            try:
                gms = self.seg.groups_torch(gray_small, S).to(torch.uint8).cpu().numpy()
            except Exception as e:      # noqa
                self.log(f"  🧩 scene segmentation switched off ({type(e).__name__})")
                self.seg = None
        Ls = gray_small[:, 0].float().cpu().numpy() * 100.0
        fulls = None
        if src is not None:                                       # one GPU->CPU copy for the whole batch
            fulls = (src.float().mean(1).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()

        def one(i):
            fm, n = None, 0
            if fulls is not None:
                lms = self._faces().find(fulls[i])
                if lms:
                    n = len(lms)
                    fm = face_mask(lms, S, S, S / fulls.shape[2], S / fulls.shape[1])
            g = lambda k, d: getattr(self, k, d)                  # noqa: E731  (tuned settings, or the defaults)
            f, conf = fuse(A[i], self.trust, Ls[i], self.learned, fm, g("prior", 0.45), g("calm", 0.2),
                           g("edge", 1 / 128), g("limit", 1.0), None if gms is None else gms[i], g("segw", 0.5),
                           g("skin_w", 0.65))
            om = getattr(self, "objects", None)
            if om is not None and gms is not None:                # 🧱 the same kind of thing keeps its colour
                try:
                    f = om.apply(f, conf, Ls[i], gms[i])
                except Exception:       # noqa
                    self.objects = None
            return f, n, float((1.0 - conf).mean()), conf.astype(np.float16)

        pool = self.pool()
        if pool is not None:
            futs = [pool.submit(one, i) for i in range(A.shape[0])]
            get = lambda: [f.result() for f in futs]              # noqa: E731
        else:
            done = [one(i) for i in range(A.shape[0])]
            get = lambda: done                                    # noqa: E731
        h = _Pending(self, get, device)
        if getattr(self, "tiny", None) is not None:
            h.tiny = A[:, self.tiny]                          # DDColor Tiny's own colours (Fast mode)
        return h

    def predict(self, gray_small, device, src=None):
        """gray_small (B,3,S,S) torch 0..1; src (B,3,H,W) the full frames (for finding faces) -> ab torch."""
        return self.predict_start(gray_small, device, src).result()

    def new_film(self):
        """A new film starts: the 🧱 object colour memory starts empty (another film, other places)."""
        om = getattr(self, "objects", None)
        if om is not None:
            om.reset()

    def close(self):
        for name in ("_pool", "_gpool"):
            p = getattr(self, name, None)
            if p is not None:
                p.shutdown(wait=False)
                setattr(self, name, None)
