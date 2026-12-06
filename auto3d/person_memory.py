# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""👤 Remember each person - the same actor keeps the same skin colour through the whole film, and the same
clothing colours within a scene.

Every face is found (YuNet, already used by the program) and recognised (SFace, OpenCV's free face-recognition
model, Apache 2.0, 39 MB): a 128-number "face print" tells whether this is someone seen before. For each person the
program remembers their skin colour (over the whole film) and their clothing colour (within the current scene). When
the colour AI gives them a different skin tone in a later shot, or their shirt changes colour from one shot to the
next, the colours are moved back toward what was remembered - gently, only on that face and that upper body.
👤 Actor library: people seen often in a film are remembered across ALL your films (settings\\actor_library.json:
only a face print - 128 numbers - and the skin and hair colours, no pictures; nothing is uploaded). The next film
with the same actor starts from their known colours and still adapts to that film's light. It is part of the
💾 learning backup; "Forget actors" empties it."""
import os

import numpy as np

SFACE = "face_recognition_sface_2021dec.onnx"
REPO = "opencv/face_recognition_sface"
SAME_PERSON = 0.363                 # SFace cosine-similarity threshold for "the same person"
SKIN_PULL, CLOTH_PULL = 0.6, 0.5    # how far colours are moved back toward the memory
SKIN_MAX, CLOTH_MAX = 12.0, 15.0    # most a colour is moved (Lab units)
HAIR_PULL, HAIR_MAX = 0.5, 12.0     # 💇 hair colour (whole film / library)
LIB_MIN_SIGHTINGS = 8               # seen this often in a film -> kept in the actor library
LIB_START_N = 6                     # a library actor starts with this much "confidence" (still adapts to the film)
LIB_MAX = 500                       # actors in the library (oldest-seen are dropped)
MIN_FACE = 18                       # px (on the picture the colours are worked out on)


def sface_path():
    from .facerestore import FACE_DIR
    return os.path.join(FACE_DIR, SFACE)


def is_installed():
    p = sface_path()
    return os.path.exists(p) and os.path.getsize(p) > 1_000_000


def download(log=print, stop=None):
    if is_installed():
        return sface_path()
    from .hfget import hf_file
    log("Face recognition model (SFace, Apache 2.0, 39 MB)")
    return hf_file(REPO, SFACE, sface_path(), log=log, what="SFace face recognition", min_bytes=1_000_000, stop=stop)


class PersonMemory:
    def __init__(self, log=print, detector=None, recognizer=None):
        """detector(bgr_u8) -> rows (x, y, w, h, 10 landmark numbers, score); recognizer(bgr_u8, row) -> feature."""
        self.people = []                # dicts: feat, skin (a, b), skin_n, cloth (a, b), cloth_n, hair, hair_n
        self.people += library_people()  # 👤 actors from earlier films
        self.det, self.rec = detector, recognizer
        if detector is None or recognizer is None:
            import cv2
            from .facerestore import _yunet_path
            yn = cv2.FaceDetectorYN.create(_yunet_path(log), "", (320, 320), 0.7, 0.3, 50)
            sf = cv2.FaceRecognizerSF.create(sface_path(), "")

            def det(bgr):
                yn.setInputSize((bgr.shape[1], bgr.shape[0]))
                _, f = yn.detect(bgr)
                return [] if f is None else list(f)

            def rec(bgr, row):
                return sf.feature(sf.alignCrop(bgr, np.asarray(row, np.float32))).ravel()
            self.det, self.rec = det, rec
        log("  👤 Claude Colorizer AI remembers each person's colours (face recognition ready)")

    def new_scene(self):
        for p in self.people:           # clothes can change between scenes; skin does not
            p["cloth_n"] = 0

    def _who(self, feat):
        f = feat / (np.linalg.norm(feat) + 1e-9)
        best, best_s = None, SAME_PERSON
        for p in self.people:
            s = float(np.dot(p["feat"], f))
            if s >= best_s:
                best, best_s = p, s
        if best is None:
            best = dict(feat=f, skin=np.zeros(2), skin_n=0, cloth=np.zeros(2), cloth_n=0, hair=np.zeros(2),
                        hair_n=0, seen=0)
            self.people.append(best)
        else:                            # the face print gets a little better with every sighting
            best["feat"] = best["feat"] * 0.9 + f * 0.1
            best["feat"] /= np.linalg.norm(best["feat"]) + 1e-9
        return best

    @staticmethod
    def _regions(row, H, W, a, b, L=None):
        x, y, w, h = [float(v) for v in row[:4]]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = x + w / 2, y + h * 0.55
        face = ((xx - cx) / (w * 0.42)) ** 2 + ((yy - cy) / (h * 0.5)) ** 2 < 1.0
        if L is not None:       # by the face shape and brightness - so a WRONG (e.g. greenish) skin is fixed too
            skin = face & (L > 22) & (L < 94)
        else:
            from .claude_color import skin_like
            skin = face & (skin_like(a, b) > 0.15)
        torso = (xx > x - 0.5 * w) & (xx < x + 1.5 * w) & (yy > y + 1.25 * h) & (yy < y + 3.4 * h)
        return skin, torso

    @staticmethod
    def _hair(row, H, W, a, b, L):
        """💇 the hair: above and around the top of the face (outside the face oval), not the bright background."""
        x, y, w, h = [float(v) for v in row[:4]]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx = x + w / 2
        band = ((xx - cx) / (w * 0.62)) ** 2 + ((yy - (y + h * 0.18)) / (h * 0.42)) ** 2 < 1.0
        face = ((xx - cx) / (w * 0.42)) ** 2 + ((yy - (y + h * 0.55)) / (h * 0.5)) ** 2 < 1.0
        return band & ~face & (yy < y + h * 0.35) & (L < 85)     # (brown hair has skin-like colour: by place)

    @staticmethod
    def _pull(a, b, m, target, n, pull, limit):
        if n < 2 or m.sum() < 12:
            return a, b
        cur = np.array([a[m].mean(), b[m].mean()])
        shift = np.clip((target - cur) * pull, -limit, limit)
        import cv2
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
        return a + shift[0] * soft, b + shift[1] * soft

    def apply(self, L, ab, cut=False):
        """L (H,W) 0..100, ab (2,H,W) -> ab with each known person's colours kept the same. numpy."""
        if cut:
            self.new_scene()
        H, W = L.shape
        g = np.clip(L / 100.0 * 255, 0, 255).astype(np.uint8)
        bgr = np.ascontiguousarray(np.repeat(g[..., None], 3, 2))
        try:
            rows = [r for r in self.det(bgr) if min(r[2], r[3]) >= MIN_FACE]
        except Exception:      # noqa
            return ab
        if not rows:
            return ab
        a, b = ab[0].astype(np.float32).copy(), ab[1].astype(np.float32).copy()
        for row in rows:
            try:
                p = self._who(np.asarray(self.rec(bgr, row), np.float32))
            except Exception:      # noqa
                continue
            skin, torso = self._regions(row, H, W, a, b, L)
            hair = self._hair(row, H, W, a, b, L)
            p.setdefault("hair", np.zeros(2))
            p.setdefault("hair_n", 0)
            p["seen"] = p.get("seen", 0) + 1
            a, b = self._pull(a, b, skin, p["skin"], p["skin_n"], SKIN_PULL, SKIN_MAX)
            a, b = self._pull(a, b, torso, p["cloth"], p["cloth_n"], CLOTH_PULL, CLOTH_MAX)
            a, b = self._pull(a, b, hair, p["hair"], p["hair_n"], HAIR_PULL, HAIR_MAX)
            for key, m in (("skin", skin), ("cloth", torso), ("hair", hair)):   # remember (running average)
                if m.sum() >= 12:
                    v = np.array([ab[0][m].mean(), ab[1][m].mean()])
                    n = p[key + "_n"] + 1
                    w = 1.0 / min(n, 30)
                    if p[key + "_n"] >= 2:      # a sighting far from the memory (a bad shot) hardly changes it
                        w *= float(np.exp(-np.sum((v - p[key]) ** 2) / (2 * 8.0 ** 2)))
                    p[key] = p[key] * (1 - w) + v * w
                    p[key + "_n"] = n
        return np.stack([a, b]).astype(ab.dtype)


# ------------------------------------------------------------------ 👤 actor library (across films)
def library_path():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "actor_library.json")


def _pack(feat):
    import base64
    return base64.b64encode(np.asarray(feat, np.float16).tobytes()).decode()


def _unpack(txt):
    import base64
    return np.frombuffer(base64.b64decode(txt), np.float16).astype(np.float32)


def load_library():
    import json
    try:
        with open(library_path(), encoding="utf-8") as f:
            d = json.load(f)
        return d.get("actors", []) if isinstance(d, dict) else []
    except Exception:       # noqa
        return []


def library_people():
    """Library actors as people of the current film (they start with some confidence and keep adapting)."""
    out = []
    for e in load_library():
        try:
            f = _unpack(e["feat"])
            f /= np.linalg.norm(f) + 1e-9
            out.append(dict(feat=f, skin=np.array(e["skin"], np.float64), skin_n=min(int(e.get("skin_n", 0)), LIB_START_N),
                            cloth=np.zeros(2), cloth_n=0, hair=np.array(e.get("hair", [0, 0]), np.float64),
                            hair_n=min(int(e.get("hair_n", 0)), LIB_START_N), seen=0, lib=e.get("id")))
        except Exception:       # noqa
            continue
    return out


def save_library(people, log=print):
    """Add / update the actors seen often in this film. Returns how many actors the library has."""
    import json
    import time
    lib = {e.get("id"): e for e in load_library()}
    now = time.strftime("%Y-%m-%d")
    added = 0
    for p in people:
        if p.get("seen", 0) < LIB_MIN_SIGHTINGS or p.get("skin_n", 0) < 2:
            continue
        pid = p.get("lib") or f"a{int(time.time() * 1000) % 10 ** 10}{len(lib)}"
        old = lib.get(pid, {})
        lib[pid] = {"id": pid, "feat": _pack(p["feat"]), "skin": [round(float(v), 2) for v in p["skin"]],
                    "skin_n": int(min(p["skin_n"], 30)), "hair": [round(float(v), 2) for v in p.get("hair", [0, 0])],
                    "hair_n": int(min(p.get("hair_n", 0), 30)), "films": int(old.get("films", 0)) + 1, "last": now}
        p["lib"] = pid
        added += 0 if old else 1
    actors = sorted(lib.values(), key=lambda e: e.get("last", ""), reverse=True)[:LIB_MAX]
    tmp = library_path() + ".tmp"
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "actors": actors}, f)
    os.replace(tmp, library_path())
    if added:
        log(f"  👤 {added} new actor(s) remembered for your next films ({len(actors)} in the actor library).")
    return len(actors)


def forget_library():
    if os.path.exists(library_path()):
        os.remove(library_path())


def make(log=print):
    """A PersonMemory, or None when the face-recognition model is not installed."""
    from .facerestore import FACE_DIR, YUNET
    yn = os.path.join(FACE_DIR, YUNET)
    if not (os.path.exists(yn) and os.path.getsize(yn) > 100_000):        # never downloaded while colorizing
        return None
    if not is_installed():
        log("  👤 face recognition not installed - run download_models.bat so Claude Colorizer AI can remember "
            "each person's colours")
        return None
    try:
        return PersonMemory(log)
    except Exception as e:      # noqa
        log(f"  👤 person memory not used ({type(e).__name__}: {str(e)[:80]})")
        return None
