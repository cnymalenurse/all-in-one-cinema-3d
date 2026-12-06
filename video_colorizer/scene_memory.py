"""Scene memory: remembers the colors of places, tones and (when a face detector is available) people and their
clothing from earlier scenes, so a later scene that shows the same thing is colorized to match.

Everything here is local, in-memory for the current job only, and works on plausible-color estimates; the first
appearance of a place or person becomes the reference. Only chroma (Lab a/b) is adjusted, so luminance and detail
always come from the source frame.
"""
import logging
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)
PLACE_MATCH = 0.80
PERSON_MATCH = 0.94
TONE_BINS = 8
TONE_STRENGTH = 0.5
TONE_MAX_SHIFT = 8.0
PERSON_STRENGTH = 0.6
PERSON_MAX_SHIFT = 14.0
DETECT_EVERY = 4


def _yunet_detector():
    """YuNet (MIT, bundled in third_party/yunet) via OpenCV's DNN; works on OpenCV 4 and 5."""
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "yunet",
                        "face_detection_yunet_2023mar.onnx")
    if not os.path.isfile(path) or not hasattr(cv2, "FaceDetectorYN"):
        return None
    try:
        net = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.7, 0.3, 200)
    except cv2.error:
        logger.warning("YuNet could not be initialized; trying Haar face detection.", exc_info=True)
        return None

    lock = threading.Lock()
    fallback = None
    failed = False

    def detect(gray):
        nonlocal fallback, failed
        scale = min(1.0, 640.0 / max(gray.shape))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR) if small.ndim == 2 else small
        with lock:
            if not failed:
                try:
                    net.setInputSize((bgr.shape[1], bgr.shape[0]))
                    _, faces = net.detect(bgr)
                except cv2.error:
                    logger.warning("YuNet face detection failed; switching to Haar face detection for this job.",
                                   exc_info=True)
                    failed = True
                    fallback = _haar_detector()
            if failed:
                if fallback is None:
                    raise RuntimeError("YuNet failed and the Haar face detector is unavailable.")
                return fallback(gray)
        out = []
        for f in (faces if faces is not None else []):
            x, y, w, h = (int(round(v / scale)) for v in f[:4])
            x, y = max(0, x), max(0, y)
            if w >= 16 and h >= 16:
                out.append((x, y, w, h))
        return out
    return detect


def make_face_detector():
    """Bundled YuNet face detector, else OpenCV's Haar cascade, else None (people memory is then skipped)."""
    detector = _yunet_detector()
    if detector is not None:
        return detector
    return _haar_detector()


def _haar_detector():
    try:
        import os
        cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        if cascade.empty():
            return None
    except (AttributeError, cv2.error):
        return None

    lock = threading.Lock()

    def detect(gray):
        scale = min(1.0, 400.0 / max(gray.shape))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        with lock:
            boxes = cascade.detectMultiScale(small, 1.15, 6, minSize=(24, 24))
        return [tuple(int(v / scale) for v in box) for box in boxes]
    return detect


def thumbnail(gray):
    small = cv2.resize(cv2.GaussianBlur(gray, (0, 0), 2), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean()
    norm = float(np.linalg.norm(small))
    return (small / norm).ravel() if norm > 1e-3 else small.ravel()


def _ab(color_bgr_or_lab_region):
    lab = cv2.cvtColor(color_bgr_or_lab_region, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[:, :, 1:].reshape(-1, 2).mean(axis=0)


def tone_palette(gray, color):
    """Mean chroma per luminance band, or NaN where the band is (almost) empty."""
    return _tone_palette_lab(gray, cv2.cvtColor(color, cv2.COLOR_BGR2LAB))


def _tone_palette_lab(gray, lab):
    palette = np.full((TONE_BINS, 2), np.nan, np.float32)
    values = np.arange(256, dtype=np.float64)
    for channel in (1, 2):
        # Histogram channels span the one-channel gray image followed by the three Lab channels.
        histogram = cv2.calcHist([gray, lab], [0, channel + 1], None, [TONE_BINS, 256],
                                 [0, 256, 0, 256])
        counts = histogram.sum(axis=1)
        valid = counts > .01 * gray.size
        sums = histogram.astype(np.float64) @ values
        palette[valid, channel - 1] = sums[valid] / counts[valid]
    return palette


def _regions(box, shape):
    """Face core and the clothing area below the face, clipped to the frame."""
    x, y, w, h = box
    height, width = shape[:2]
    face = (max(0, x + w // 5), max(0, y + h // 5), min(width, x + 4 * w // 5), min(height, y + 4 * h // 5))
    cloth = (max(0, x - w // 4), min(height, y + int(1.15 * h)), min(width, x + w + w // 4),
             min(height, y + int(2.6 * h)))
    return face, cloth


def _hist(gray, rect):
    x0, y0, x1, y1 = rect
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    h = cv2.calcHist([gray[y0:y1, x0:x1]], [0], None, [16], [0, 256]).ravel()
    return h / max(float(h.sum()), 1.0)


def descriptor(gray, box, include_clothing=True):
    face, cloth = _regions(box, gray.shape)
    f = _hist(gray, face)
    c = _hist(gray, cloth) if include_clothing else None
    if f is None:
        return None
    vec = np.concatenate([f, c if c is not None else np.zeros(16, np.float32)])
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


class SceneMemory:
    def __init__(self, detector="auto", track_clothing=True):
        self.detector = make_face_detector() if detector == "auto" else detector
        self.track_clothing = track_clothing
        self.places = []
        self.people = []

    def observe(self, gray, color):
        """Look at one scene's representative frame (source gray + its colorized version) and return its guide."""
        thumb = thumbnail(gray)
        palette = tone_palette(gray, color)
        mean_ab = _ab(color)
        best, best_sim = None, 0.0
        for place in self.places:
            sim = float(np.dot(thumb, place["thumb"]))
            if sim > best_sim:
                best, best_sim = place, sim
        guide = {"anchor": mean_ab, "tone": palette, "remembered_place": False, "people": [],
                 "detect": self.detector, "track_clothing": self.track_clothing}
        if best is not None and best_sim >= PLACE_MATCH:
            guide["anchor"], guide["tone"], guide["remembered_place"] = best["ab"], best["tone"], True
        else:
            self.places.append({"thumb": thumb, "ab": mean_ab, "tone": palette})
        if self.detector is not None:
            for box in self.detector(gray):
                guide["people"].append(self._person(gray, color, box))
            guide["people"] = [p for p in guide["people"] if p is not None]
        return guide

    def _person(self, gray, color, box):
        desc = descriptor(gray, box, include_clothing=self.track_clothing)
        if desc is None:
            return None
        face, cloth = _regions(box, gray.shape)
        skin = _ab(color[face[1]:face[3], face[0]:face[2]])
        clothes = (_ab(color[cloth[1]:cloth[3], cloth[0]:cloth[2]])
                   if self.track_clothing and cloth[3] - cloth[1] > 4 and cloth[2] - cloth[0] > 4 else None)
        for known in self.people:
            if float(np.dot(desc, known["desc"])) >= PERSON_MATCH:
                return {"desc": known["desc"], "skin": known["skin"], "cloth": known["cloth"], "remembered": True}
        entity = {"desc": desc, "skin": skin, "cloth": clothes}
        self.people.append(entity)
        return {**entity, "remembered": False}


def _rect_mask(shape, rect, feather):
    x0, y0, x1, y1 = rect
    mask = np.zeros(shape[:2], np.float32)
    mask[y0:y1, x0:x1] = 1.0
    sigma = max(1.0, feather)
    return cv2.GaussianBlur(mask, (0, 0), sigma)


def apply_guide(color, gray, guide, state, frame_no):
    """Pull this frame's chroma toward what the scene memory remembers. Luma is untouched."""
    if not guide:
        return color
    tone, people = guide.get("tone"), guide.get("people") or []
    use_tone = guide.get("remembered_place") and tone is not None and not np.all(np.isnan(tone))
    if not use_tone and not people:
        return color
    raw_lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
    lab = raw_lab.astype(np.float32)
    changed = False
    if use_tone:
        current = _tone_palette_lab(gray, raw_lab)
        centers = (np.arange(TONE_BINS) + 0.5) * (256.0 / TONE_BINS)
        ok = ~np.isnan(tone[:, 0]) & ~np.isnan(current[:, 0])
        if int(ok.sum()) >= 2:
            delta = np.clip((tone[ok] - current[ok]) * TONE_STRENGTH, -TONE_MAX_SHIFT, TONE_MAX_SHIFT)
            for c in range(2):
                lookup = np.interp(np.arange(256), centers[ok], delta[:, c])
                lab[:, :, 1 + c] += cv2.LUT(gray, lookup)
            changed = True
    if people and guide.get("detect") is not None:
        if frame_no - state.get("detect_at", -999) >= DETECT_EVERY or "boxes" not in state:
            state["boxes"] = guide["detect"](gray)
            state["detect_at"] = frame_no
        for box in state["boxes"]:
            desc = descriptor(gray, box, include_clothing=guide.get("track_clothing", True))
            if desc is None:
                continue
            known = max(people, key=lambda p: float(np.dot(desc, p["desc"])))
            if float(np.dot(desc, known["desc"])) < PERSON_MATCH - 0.04:
                continue
            face, cloth = _regions(box, gray.shape)
            for rect, target in ((face, known["skin"]), (cloth, known["cloth"])):
                if rect == cloth and not guide.get("track_clothing", True):
                    continue
                if target is None or rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4:
                    continue
                region = lab[rect[1]:rect[3], rect[0]:rect[2], 1:]
                shift = np.clip((target - region.reshape(-1, 2).mean(axis=0)) * PERSON_STRENGTH,
                                -PERSON_MAX_SHIFT, PERSON_MAX_SHIFT)
                mask = _rect_mask(gray.shape, rect, max(2.0, (rect[2] - rect[0]) / 8.0))
                lab[:, :, 1] += mask * shift[0]
                lab[:, :, 2] += mask * shift[1]
                changed = True
    if not changed:
        return color
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
