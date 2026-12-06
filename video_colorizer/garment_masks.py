"""Local, opt-in building blocks for face-associated garment color repair."""
import hashlib
import os
import shutil
import tempfile
import urllib.request

import cv2
import numpy as np


MODEL_HASHES = {
    "clothing": "35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0",
    "face": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}
MODEL_DOWNLOADS = {
    "clothing": (
        "clothing_segmentation.onnx", 16454560,
        "https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/"
        "6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx",
    ),
    "face": (
        "face_recognition_sface_2021dec.onnx", 38696353,
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
}


class GarmentSetupCancelled(RuntimeError):
    pass


def verify_model(path, kind):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_HASHES[kind]:
        raise ValueError(f"The selected {kind} model failed integrity verification.")


def install_garment_models(directory, network_allowed, progress=None, cancel_check=None,
                          kinds=("clothing", "face")):
    """Download only pinned, hash-verified models after the caller obtains consent."""
    paths = {}
    if not kinds or len(set(kinds)) != len(kinds) or any(kind not in MODEL_DOWNLOADS for kind in kinds):
        raise ValueError("Choose clothing and/or face model downloads without duplicates.")
    total = sum(MODEL_DOWNLOADS[kind][1] for kind in kinds)
    done = 0

    def check_cancelled():
        if cancel_check and cancel_check():
            raise GarmentSetupCancelled("Clothing matching setup was cancelled.")

    for kind in kinds:
        name, size, url = MODEL_DOWNLOADS[kind]
        check_cancelled()
        destination = os.path.join(directory, name)
        if os.path.exists(destination):
            verify_model(destination, kind)
        else:
            if not network_allowed():
                raise RuntimeError(
                    "Turn on 'Allow this app to use the internet' to download clothing matching models.")
            os.makedirs(directory, exist_ok=True)
            if shutil.disk_usage(directory).free < size + 64 * 1024 ** 2:
                raise OSError("Not enough disk space for clothing matching models.")
            descriptor, temporary = tempfile.mkstemp(prefix=".clothing-model-", dir=directory)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    request = urllib.request.Request(url, headers={"User-Agent": "AI-Video-Colorizer/1.0"})
                    with urllib.request.urlopen(request, timeout=30) as response:
                        received = 0
                        while True:
                            check_cancelled()
                            if not network_allowed():
                                raise GarmentSetupCancelled("App internet access was turned off; setup stopped.")
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            received += len(block)
                            if received > size:
                                raise ValueError(f"The {kind} model download exceeded its expected size.")
                            stream.write(block)
                            if progress:
                                progress(done + received, total)
                if received != size:
                    raise ValueError(f"The {kind} model download was incomplete.")
                verify_model(temporary, kind)
                check_cancelled()
                if not network_allowed():
                    raise GarmentSetupCancelled("App internet access was turned off; setup stopped.")
                # Publish a complete verified file without replacing an existing file.
                os.link(temporary, destination)
            finally:
                os.remove(temporary)
        paths[kind] = destination
        done += size
        if progress:
            progress(done, total)
    check_cancelled()
    return paths


def connected_garment(probability, face, threshold=0.6):
    """Keep the clothing component attached to the detected face's torso."""
    height, width = probability.shape
    binary = (probability >= threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels = cv2.connectedComponents(binary)
    x, y, w, h = face[:4]
    x0, x1 = max(0, int(x)), min(width, int(x + w))
    y0, y1 = max(0, int(y + 1.15 * h)), min(height, int(y + 1.8 * h))
    if x0 >= x1 or y0 >= y1:
        return np.zeros_like(binary, dtype=bool)
    sizes = np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=count)
    sizes[0] = 0
    if not sizes.max():
        return np.zeros_like(binary, dtype=bool)
    return labels == int(np.argmax(sizes))


def fuse_masks(current, neighbors, radius=6):
    """Expand only near the current garment when two warped masks agree."""
    if len(neighbors) < 2:
        return current.copy()
    size = 2 * radius + 1
    nearby = cv2.dilate(current.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    agreement = np.sum(np.stack(neighbors).astype(bool), axis=0) >= 2
    return current | (nearby & agreement)


def _flow_maps(previous_gray, gray):
    height, width = gray.shape
    flow = cv2.calcOpticalFlowFarneback(gray, previous_gray, None, .5, 3, 21, 3, 5, 1.2, 0)
    reverse = cv2.calcOpticalFlowFarneback(previous_gray, gray, None, .5, 3, 21, 3, 5, 1.2, 0)
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    mx, my = x + flow[:, :, 0], y + flow[:, :, 1]
    back = cv2.remap(reverse, mx, my, cv2.INTER_LINEAR)
    old_gray = cv2.remap(previous_gray, mx, my, cv2.INTER_LINEAR)
    valid = ((mx >= 0) & (my >= 0) & (mx < width - 1) & (my < height - 1) &
             (np.linalg.norm(flow + back, axis=2) <= 1.5) &
             (cv2.absdiff(gray, old_gray) <= 20))
    return mx, my, valid


def warp_mask(previous_mask, previous_gray, gray, maps=None):
    """Warp a previous mask only where motion and brightness agree."""
    mx, my, valid = _flow_maps(previous_gray, gray) if maps is None else maps
    return (cv2.remap(previous_mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST) > 0) & valid


def garment_signature(gray, mask, face):
    """Use a normalized torso luminance histogram as an outfit-change safeguard."""
    x, y, w, h = face[:4]
    height, width = gray.shape
    x0, x1 = max(0, int(x)), min(width, int(x + 2.2 * w))
    y0, y1 = max(0, int(y + 1.1 * h)), min(height, int(y + 2.1 * h))
    if x0 >= x1 or y0 >= y1:
        return None
    pixels = gray[y0:y1, x0:x1][mask[y0:y1, x0:x1]]
    if pixels.size < 100:
        return None
    normalized = np.clip(pixels.astype(np.float32) / max(float(np.median(pixels)), 12), 0, 3.99)
    histogram = np.histogram(normalized, bins=12, range=(0, 4))[0].astype(np.float32)
    return histogram / histogram.sum()


class GarmentMemory:
    """Keep the first confident color only for a unique face and similar clothing."""
    def __init__(self, max_gap=1800):
        self.people = []
        self.max_gap = max_gap

    def target(self, face_feature, signature, candidate, frame_no=0):
        if signature is None or float(np.linalg.norm(face_feature)) < 1e-6:
            return None
        self.people = [person for person in self.people
                       if frame_no - person["last_seen"] <= self.max_gap]
        index = match_face(face_feature, [person["face"] for person in self.people])
        if index is None:
            # Do not enroll a second identity if any known face is a plausible ambiguous match.
            if self.people and match_face(face_feature, [p["face"] for p in self.people], .45, .0) is not None:
                return None
            if candidate is None:
                return None
            self.people.append({"face": np.asarray(face_feature, np.float32).copy(),
                                "signature": signature.copy(), "target": candidate.copy(),
                                "last_seen": frame_no})
            return candidate.copy()
        person = self.people[index]
        distance = .5 * float(np.abs(signature - person["signature"]).sum())
        if distance > .35:
            return None
        person["last_seen"] = frame_no
        return person["target"].copy()


def initial_torso_color(frame, mask, face):
    """Estimate the first visible dominant chroma, or return None if ambiguous."""
    height, width = frame.shape[:2]
    x, y, w, h = face[:4]
    x0, x1 = max(0, int(x + .5 * w)), min(width, int(x + 2.2 * w))
    y0, y1 = max(0, int(y + 1.1 * h)), min(height, int(y + 1.65 * h))
    if x0 >= x1 or y0 >= y1:
        return None
    region = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    selected = mask[y0:y1, x0:x1].copy()
    if np.count_nonzero(selected) < 50:
        return None
    light = region[:, :, 0]
    upper = min(245.0, float(np.median(light[selected])) + 25.0)
    ab = region[:, :, 1:] - 128.0
    chroma = np.linalg.norm(ab, axis=2)
    selected &= (light > 2) & (light < upper) & (chroma > 7)
    if np.count_nonzero(selected) < 50:
        return None
    values = ab[selected]
    target = np.median(values, axis=0)
    length = float(np.linalg.norm(target))
    if length < 7:
        return None
    alignment = (values @ target) / np.maximum(np.linalg.norm(values, axis=1) * length, 1e-6)
    if float(np.mean(alignment > .7)) < .65:
        return None
    return target


def apply_color(frame, mask, target):
    """Replace dark garment chroma while keeping the frame's own luminance."""
    if not np.any(mask):
        return frame
    inside = mask.astype(np.uint8)
    x, y, width, height = cv2.boundingRect(inside)
    x0, y0 = max(0, x - 1), max(0, y - 1)
    x1, y1 = min(frame.shape[1], x + width + 1), min(frame.shape[0], y + height + 1)
    region = frame[y0:y1, x0:x1]
    selected = mask[y0:y1, x0:x1]
    inside = inside[y0:y1, x0:x1]
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    highlight = min(245.0, max(70.0, float(np.median(gray[selected])) + 30.0))
    alpha = np.clip(distance / 3.0, 0, 1) * np.clip((highlight - gray) / 25.0, 0, 1)
    lab[:, :, 1:] += (np.asarray(target, np.float32) + 128.0 - lab[:, :, 1:]) * alpha[:, :, None]
    corrected = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    corrected[alpha <= 0] = region[alpha <= 0]
    output = frame.copy()
    output[y0:y1, x0:x1] = corrected
    return output


class LocalGarmentModels:
    """Use verified local models; inference never accesses the network."""
    def __init__(self, clothing_path, face_path=None, *, recognize=True):
        verify_model(clothing_path, "clothing")
        self.clothing_path = clothing_path
        if recognize:
            verify_model(face_path, "face")
        detector_path = os.path.join(os.path.dirname(__file__), "third_party", "yunet",
                                     "face_detection_yunet_2023mar.onnx")
        self.detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), .65, .3, 200)
        self.recognizer = cv2.FaceRecognizerSF.create(face_path, "") if recognize else None
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is required for clothing repair. Run setup again to install it.") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.segmenter = ort.InferenceSession(
            clothing_path, sess_options=options, providers=["CPUExecutionProvider"])
        self.segmenter_input = self.segmenter.get_inputs()[0].name

    def clone_for_repair(self):
        return LocalGarmentModels(self.clothing_path, recognize=False)

    def faces(self, frame):
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else list(faces)

    def feature(self, frame, face):
        return self.recognizer.feature(self.recognizer.alignCrop(frame, face)).ravel().copy()

    def mask(self, frame, face):
        height, width = frame.shape[:2]
        x, y, w, h = face[:4]
        probabilities = np.zeros((height, width), np.float32)
        for scale in (2.5, 3.2, 4.0):
            side = max(w, h) * scale
            cx, cy = x + w * .5, y + h * 1.45
            x0, y0 = max(0, int(cx - side * .5)), max(0, int(cy - side * .5))
            x1, y1 = min(width, int(cx + side * .5)), min(height, int(cy + side * .5))
            if x1 <= x0 or y1 <= y0:
                continue
            rgb = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (256, 256)), cv2.COLOR_BGR2RGB)
            tensor = (rgb.astype(np.float32) / 127.5 - 1.0)[None]
            logits = self.segmenter.run(None, {self.segmenter_input: tensor})[0][0]
            logits -= logits.max(axis=2, keepdims=True)
            exp = np.exp(logits)
            score = exp[:, :, 4] / exp.sum(axis=2)
            crop = cv2.resize(score, (x1 - x0, y1 - y0))
            probabilities[y0:y1, x0:x1] = np.maximum(probabilities[y0:y1, x0:x1], crop)
        return connected_garment(probabilities, face)

    def scene_probabilities(self, frame):
        rgb = cv2.cvtColor(cv2.resize(frame, (256, 256)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 127.5 - 1.0)[None]
        logits = self.segmenter.run(None, {self.segmenter_input: tensor})[0][0]
        logits -= logits.max(axis=2, keepdims=True)
        exp = np.exp(logits)
        probabilities = exp / exp.sum(axis=2, keepdims=True)
        return cv2.resize(probabilities[:, :, [1, 4]], (frame.shape[1], frame.shape[0]))


def _incomplete_fabric(frame, mask, target, *, allow_remembered=False):
    result = np.zeros_like(mask)
    if not np.any(mask):
        return result
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    selected = mask[y:y + height, x:x + width]
    lab = cv2.cvtColor(frame[y:y + height, x:x + width], cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[:, :, 1:] - 128.0
    chroma = np.linalg.norm(ab, axis=2)
    strength = float(np.linalg.norm(target))
    alignment = (ab @ target) / np.maximum(chroma * strength, 1e-6)
    reference = selected & (alignment > .9) & (chroma >= strength * .7)
    if np.count_nonzero(reference) < max(50, int(np.count_nonzero(selected) * .04)):
        if not allow_remembered:
            return result
        reference = selected & (lab[:, :, 0] >= 6) & (lab[:, :, 0] < 200)
        if np.count_nonzero(reference) < 100:
            return result
    ceiling = min(200.0, max(55.0, float(np.percentile(lab[:, :, 0][reference], 75)) + 25))
    # Keep bright numbers/trim, deep blacks and already confident colors unchanged.
    weak = chroma < max(7.0, strength * .7)
    drift = (alignment < .65) & (chroma < strength * 1.15)
    result[y:y + height, x:x + width] = (
        selected & (lab[:, :, 0] >= 6) & (lab[:, :, 0] < ceiling) & (weak | drift))
    return result


def inpaint_fabric_color(original, corrected, garment, missing, target):
    """Inpaint chroma only, with donors restricted to matching fabric, never the background."""
    if not np.any(missing):
        return corrected
    x, y, width, height = cv2.boundingRect(garment.astype(np.uint8))
    region = original[y:y + height, x:x + width]
    selected = missing[y:y + height, x:x + width]
    fabric = garment[y:y + height, x:x + width]
    source_lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
    scale = min(1.0, 128.0 / max(height, width))
    lab = (cv2.resize(source_lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
           if scale < 1 else source_lab)
    holes = cv2.resize(selected.astype(np.uint8), (lab.shape[1], lab.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
    small_fabric = cv2.resize(fabric.astype(np.uint8), (lab.shape[1], lab.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
    ab = lab[:, :, 1:].astype(np.float32) - 128.0
    chroma = np.linalg.norm(ab, axis=2)
    strength = float(np.linalg.norm(target))
    alignment = (ab @ target) / np.maximum(chroma * strength, 1e-6)
    trusted = small_fabric & (holes == 0) & (alignment > .9) & (chroma >= strength * .7)
    donors = np.where(trusted[:, :, None], ab, target).astype(np.float32)
    filled = np.stack([cv2.inpaint(np.ascontiguousarray(donors[:, :, channel]), holes, 3,
                                   cv2.INPAINT_NS) for channel in (0, 1)], axis=2)
    length = np.linalg.norm(filled, axis=2)
    filled *= np.minimum(1.0, 32.0 / np.maximum(length, 1e-6))[:, :, None]
    if scale < 1:
        filled = cv2.resize(filled, (width, height), interpolation=cv2.INTER_LINEAR)
    inside = selected.astype(np.uint8)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    alpha = np.clip(distance / 3.0, 0, 1)
    output_region = corrected[y:y + height, x:x + width]
    output_lab = source_lab if original is corrected else cv2.cvtColor(output_region, cv2.COLOR_BGR2LAB)
    channels = list(cv2.split(output_lab))
    for channel in (1, 2):
        current = channels[channel].astype(np.float32)
        delta = cv2.subtract(filled[:, :, channel - 1] + 128.0, current)
        mixed = cv2.add(current, cv2.multiply(delta, alpha))
        channels[channel] = np.clip(mixed, 0, 255).astype(np.uint8)
    painted = cv2.cvtColor(cv2.merge(channels), cv2.COLOR_LAB2BGR)
    result = corrected.copy()
    cv2.copyTo(painted, inside, result[y:y + height, x:x + width])
    return result


class IncompleteClothingRepair:
    """Fill plausible fabric dropouts from this garment, never another shot or person."""
    def __init__(self, models, fps=24):
        self.models = models
        self.detect_every = max(12, int(round(fps)))
        self.reset()

    def reset(self):
        self.previous_gray = None
        self.active = []
        self.index = 0
        self.last_detection = -self.detect_every
        self.reacquiring = False
        self.reacquire_attempts = 0

    @staticmethod
    def _refresh_tracks(tracked, detected):
        """Retain a color only for a unique, overlapping, chromatically compatible garment."""
        overlaps = np.zeros((len(tracked), len(detected)), dtype=np.float32)
        for i, old in enumerate(tracked):
            for j, new in enumerate(detected):
                overlap = np.count_nonzero(old["mask"] & new["mask"])
                denominator = min(np.count_nonzero(old["mask"]), np.count_nonzero(new["mask"]))
                if denominator:
                    overlaps[i, j] = overlap / denominator
        result = []
        matched = set()
        for i, old in enumerate(tracked):
            candidates = np.flatnonzero(overlaps[i] >= .2)
            if len(candidates) != 1:
                if not len(candidates):
                    result.append(old)
                continue
            j = int(candidates[0])
            if overlaps[i, j] < .5 or np.count_nonzero(overlaps[:, j] >= .2) != 1:
                continue
            matched.add(j)
            new = detected[j]
            old_target, new_target = old["target"], new["target"]
            cosine = float(np.dot(old_target, new_target) /
                           max(float(np.linalg.norm(old_target) * np.linalg.norm(new_target)), 1e-6))
            if cosine >= .8 and np.linalg.norm(old_target - new_target) <= 12:
                result.append({"mask": new["mask"], "target": old_target})
        for j, new in enumerate(detected):
            if j not in matched and not np.any(overlaps[:, j] >= .2):
                result.append(new)
        return result

    @staticmethod
    def _small(frame):
        scale = min(1.0, 640.0 / max(frame.shape[:2]))
        return (cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if scale < 1 else frame)

    @staticmethod
    def _motion_maps(previous_gray, gray):
        height, width = gray.shape
        scale = min(1.0, 320.0 / max(height, width))
        if scale == 1:
            return _flow_maps(previous_gray, gray)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        previous = cv2.resize(previous_gray, (small.shape[1], small.shape[0]),
                              interpolation=cv2.INTER_AREA)
        mx, my, valid = _flow_maps(previous, small)
        x, y = np.meshgrid(np.arange(small.shape[1], dtype=np.float32),
                           np.arange(small.shape[0], dtype=np.float32))
        dx = cv2.resize(mx - x, (width, height)) * (width / small.shape[1])
        dy = cv2.resize(my - y, (width, height)) * (height / small.shape[0])
        x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        mx, my = x + dx, y + dy
        valid = cv2.resize(valid.astype(np.uint8), (width, height),
                           interpolation=cv2.INTER_NEAREST) > 0
        sampled = cv2.remap(previous_gray, mx, my, cv2.INTER_LINEAR)
        valid &= ((mx >= 0) & (mx < width - 1) & (my >= 0) & (my < height - 1) &
                  (cv2.absdiff(gray, sampled) <= 20))
        return mx, my, valid

    def find(self, frame):
        """Find undercolored fabric inside a locally segmented, face-attached garment."""
        small = self._small(frame)
        detected = []
        for face in self.models.faces(small):
            mask = self.models.mask(small, face)
            mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            mask[:max(0, int(face[1] + face[3] * 1.05))] = False
            if np.count_nonzero(mask) >= 200:
                detected.append((mask, face))
        if not detected:
            return []
        overlap = np.sum(np.stack([mask for mask, _ in detected]), axis=0) > 1
        found = []
        for mask, face in detected:
            mask &= ~overlap
            target = initial_torso_color(small, mask, face)
            if target is None or float(np.linalg.norm(target)) < 9:
                continue
            target = target * min(1.0, 32.0 / float(np.linalg.norm(target)))
            missing = _incomplete_fabric(small, mask, target)
            if np.count_nonzero(missing) < max(40, int(np.count_nonzero(mask) * .005)):
                continue
            found.append({"mask": mask, "target": target})
        return found

    def process(self, original, corrected=None, motion_cache=None):
        small = self._small(original)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cut = (self.previous_gray is None or self.previous_gray.shape != gray.shape or
               float(cv2.absdiff(gray, self.previous_gray).mean()) > 28)
        if cut:
            self.reset()
        refresh = self.index - self.last_detection >= self.detect_every
        if self.active and self.previous_gray is not None and not np.array_equal(gray, self.previous_gray):
            maps = self._motion_maps(self.previous_gray, gray)
            if motion_cache is not None:
                motion_cache.update(previous=self.previous_gray, current=gray, maps=maps)
            lost = False
            for entry in self.active:
                before = np.count_nonzero(entry["mask"])
                entry["mask"] = warp_mask(entry["mask"], self.previous_gray, gray, maps)
                if before and np.count_nonzero(entry["mask"]) < before * .65:
                    lost = True
            if lost:
                if not self.reacquiring:
                    self.reacquiring = True
                    self.reacquire_attempts = 0
            self.active = [entry for entry in self.active if np.count_nonzero(entry["mask"]) >= 40]
        if self.reacquiring and self.index - self.last_detection >= 6:
            refresh = True
        if refresh:
            had_tracks = bool(self.active)
            detected = self.find(small)
            self.active = self._refresh_tracks(self.active, detected) if self.active else detected
            self.last_detection = self.index
            if self.active:
                self.reacquiring = False
                self.reacquire_attempts = 0
            elif self.reacquiring:
                self.reacquire_attempts += 1
                if self.reacquire_attempts >= 2:
                    self.reacquiring = False
            elif had_tracks:
                self.reacquiring = True
                self.reacquire_attempts = 0
        self.previous_gray = gray
        self.index += 1
        result = original if corrected is None else corrected
        if not self.active:
            return result, False
        overlap = np.sum(np.stack([entry["mask"] for entry in self.active]), axis=0, dtype=np.uint16) > 1
        overlap = cv2.resize(overlap.astype(np.uint8), (original.shape[1], original.shape[0]),
                             interpolation=cv2.INTER_NEAREST) > 0
        changed = False
        for entry in self.active:
            mask = cv2.resize(entry["mask"].astype(np.uint8), (original.shape[1], original.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
            mask &= ~overlap
            missing = _incomplete_fabric(original, mask, entry["target"])
            if np.count_nonzero(missing) < 40:
                continue
            fixed = inpaint_fabric_color(original, result, mask, missing, entry["target"])
            changed |= not np.array_equal(fixed, result)
            result = fixed
        return result, changed


class TurningGarmentRepair:
    """Follow locally identified heads and conservative, shot-local clothing colors."""
    def __init__(self, models, fps=24):
        self.models = models
        self.detect_every = max(6, int(round(fps / 4)))
        self.idle_every = max(12, int(round(fps)))
        self.reset()

    def reset(self):
        self.previous_gray = None
        self.tracks = []
        self.index = 0
        self.last_detection = -self.idle_every
        self.uncertain_regions = []
        self.blocked_mask = None

    def _lose(self, track, previous_size):
        size = np.count_nonzero(track["mask"])
        separated = all(other is track or
                        np.linalg.norm(other["center"] - track["center"]) >=
                        max(100.0, 2 * max(other["face_height"], track["face_height"]))
                        for other in self.tracks)
        if (track["target"] is not None and previous_size >= 100 and
                size >= previous_size * .85 and separated):
            self.uncertain_regions.append((track["mask"].copy(), track["target"].copy()))
        track["lost"] = 1
        track["mask"][:] = False

    @staticmethod
    def _features(gray, center, face_height):
        roi = np.zeros_like(gray)
        width = int(np.clip(face_height * .52, 12, 100))
        height = int(np.clip(face_height * .4, 10, 80))
        cv2.ellipse(roi, tuple(np.round(center).astype(int)), (width, height), 0, 0, 360, 255, -1)
        return cv2.goodFeaturesToTrack(gray, 80, .02, 6, mask=roi, blockSize=7)

    @staticmethod
    def _heads(probabilities):
        hair = (probabilities[:, :, 0] > .6).astype(np.uint8)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(hair)
        heads = []
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area >= 80 and w >= 10 and h >= 10:
                heads.append({"label": index, "box": (int(x), int(y), int(w), int(h)),
                              "area": int(area), "center": centers[index].astype(np.float32)})
        return labels, heads

    @staticmethod
    def _boundary_edges(gray):
        edges = cv2.Canny(gray, 50, 100)
        kernels = (np.ones((9, 1), np.uint8), np.ones((1, 9), np.uint8),
                   np.eye(9, dtype=np.uint8), np.fliplr(np.eye(9, dtype=np.uint8)).copy())
        lines = np.zeros_like(edges)
        for kernel in kernels:
            lines |= cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
        return cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0

    @staticmethod
    def _face_head(face, labels, heads):
        x, y, w, h = face[:4]
        height, width = labels.shape
        x0, x1 = max(0, int(x - w * .25)), min(width, int(x + w * 1.25))
        y0, y1 = max(0, int(y - h * .5)), min(height, int(y + h))
        if x0 >= x1 or y0 >= y1:
            return None
        counts = [(int(np.count_nonzero(labels[y0:y1, x0:x1] == head["label"])), head)
                  for head in heads]
        counts.sort(key=lambda item: item[0], reverse=True)
        if not counts or counts[0][0] < 30 or (len(counts) > 1 and counts[1][0] >= counts[0][0] * .7):
            return None
        return counts[0][1]

    def _observe(self, frame, gray, probabilities, flow_support=None):
        labels, heads = self._heads(probabilities)
        faces = self.models.faces(frame)
        assignments = {}
        for face in faces:
            head = self._face_head(face, labels, heads)
            if head is not None:
                assignments.setdefault(head["label"], []).append(face)
        used = set()
        for track in self.tracks:
            predicted = track["center"] + track["velocity"] if track["lost"] else track["center"]
            options = sorted((float(np.linalg.norm(head["center"] - predicted)), head["label"], head)
                             for head in heads if head["label"] not in used
                             and head["area"] >= max(80, track["area"] * .25)
                             and np.linalg.norm(head["center"] - predicted) < 120)
            if not options or (len(options) > 1 and options[1][0] - options[0][0] < 30):
                track["lost"] += 1
                track["mask"][:] = False
                continue
            _, label, head = options[0]
            if any(other is not track and not other["lost"] and
                   np.linalg.norm(head["center"] - other["center"]) < 70 for other in self.tracks):
                track["lost"] += 1
                track["mask"][:] = False
                continue
            used.add(label)
            track["head"] = head
            track["area"] = head["area"]
            associated = assignments.get(label, [])
            if track["target"] is None and len(associated) == 1:
                face = associated[0]
                garment = self.models.mask(frame, face)
                target = initial_torso_color(frame, garment, face)
                if target is not None and np.linalg.norm(target) >= 9:
                    track["target"] = target * min(1.0, 32.0 / float(np.linalg.norm(target)))
                    track["face_height"] = float(face[3])
                    track["initial_height"] = float(face[3])
            if track["lost"]:
                track["center"] = head["center"].copy()
                track["velocity"][:] = 0
            track["lost"] = 0
            track["points"] = self._features(gray, track["center"], track["face_height"])
            if track["points"] is None or len(track["points"]) < 5:
                track["lost"] = 1
                track["mask"][:] = False
        self.tracks = [track for track in self.tracks if track["lost"] <= 4]
        for head in heads:
            if head["label"] in used or len(self.tracks) >= 4:
                continue
            if any(np.linalg.norm(head["center"] - track["center"]) < 100 for track in self.tracks):
                continue
            associated = assignments.get(head["label"], [])
            target = None
            face_height = float(head["box"][3])
            center = head["center"].copy()
            if len(associated) == 1:
                face = associated[0]
                face_height = float(face[3])
                garment = self.models.mask(frame, face)
                target = initial_torso_color(frame, garment, face)
                if target is not None and np.linalg.norm(target) >= 9:
                    target = target * min(1.0, 32.0 / float(np.linalg.norm(target)))
                else:
                    target = None
                center = ((center + np.array([face[0] + face[2] / 2,
                                               face[1] + face[3] / 3])) / 2).astype(np.float32)
            points = self._features(gray, center, face_height)
            if points is None or len(points) < 5:
                continue
            self.tracks.append({"center": center, "velocity": np.zeros(2, np.float32),
                                "area": head["area"], "head": head, "points": points,
                                "face_height": face_height, "initial_height": face_height,
                                "garment_center": None, "target": target, "lost": 0,
                                "mask": np.zeros(gray.shape, bool)})
            used.add(head["label"])

        yy, xx = np.mgrid[:gray.shape[0], :gray.shape[1]]
        edges = self._boundary_edges(gray) if len(self.tracks) > 1 else None
        for track in self.tracks:
            track["mask"][:] = False
            if track["lost"] or track["target"] is None:
                continue
            hx, hy, hw, hh = track["head"]["box"]
            cx, cy = track["center"]
            half_width = min(1.6 * hw, 1.8 * track["face_height"])
            x0, x1 = max(0, int(cx - half_width)), min(gray.shape[1], int(cx + half_width))
            y0 = max(0, int(hy + .85 * hh), int(cy + .6 * track["face_height"]))
            y1 = min(gray.shape[0], int(max(hy + 3.2 * hh, cy + 2.8 * track["face_height"])))
            if x0 >= x1 or y0 >= y1:
                continue
            candidate = np.zeros_like(gray)
            candidate[y0:y1, x0:x1] = (probabilities[y0:y1, x0:x1, 1] > .7).astype(np.uint8)
            candidate[y0:y1, x0:x1] = cv2.morphologyEx(
                candidate[y0:y1, x0:x1], cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
            my_distance = np.sqrt((xx - cx) ** 2 + (yy - cy - hh) ** 2)
            for other in self.tracks:
                if other is track:
                    continue
                ox, oy = other["center"]
                if other["lost"]:
                    radius = max(80.0, other["face_height"] * 1.5)
                    candidate[((xx - ox) ** 2 + (yy - oy - other["face_height"]) ** 2) < radius ** 2] = 0
                else:
                    other_distance = np.sqrt((xx - ox) ** 2 +
                                             (yy - oy - other["face_height"]) ** 2)
                    candidate[my_distance + 35 >= other_distance] = 0
                    boundary_band = ((other_distance - my_distance > 35) &
                                     (other_distance - my_distance < max(75, track["face_height"])))
                    candidate[boundary_band & edges] = 0
            if flow_support is not None and id(track) in flow_support:
                previous_mask, valid = flow_support[id(track)]
                nearby = cv2.dilate(previous_mask.astype(np.uint8),
                                    np.ones((9, 9), np.uint8)) > 0
                candidate[~(nearby & valid)] = 0
            _, components, sizes, _ = cv2.connectedComponentsWithStats(candidate)
            seed = components[y0:min(y1, y0 + max(20, hh)),
                              max(x0, int(cx - hw * .4)):min(x1, int(cx + hw * .4))]
            counts = np.bincount(seed.ravel(), minlength=len(sizes))
            counts[0] = 0
            garment_center = track["garment_center"]
            if garment_center is not None:
                gx, gy = garment_center
                radius = max(8, int(track["face_height"] * .15))
                center_region = components[max(y0, int(gy) - radius):min(y1, int(gy) + radius),
                                           max(x0, int(gx) - radius):min(x1, int(gx) + radius)]
                if center_region.size:
                    center_counts = np.bincount(center_region.ravel(), minlength=len(sizes))
                    center_counts[0] = 0
                    counts += center_counts
            if counts.max():
                track["mask"] = cv2.erode((components == int(counts.argmax())).astype(np.uint8),
                                          np.ones((3, 3), np.uint8)) > 0
                moments = cv2.moments(track["mask"].astype(np.uint8), binaryImage=True)
                if moments["m00"]:
                    track["garment_center"] = np.array([moments["m10"] / moments["m00"],
                                                         moments["m01"] / moments["m00"]], np.float32)

    def process(self, original, corrected=None, motion_cache=None):
        result = original if corrected is None else corrected
        small = IncompleteClothingRepair._small(original)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        uncertain = set()
        flow_support = {}
        if (self.previous_gray is None or self.previous_gray.shape != gray.shape or
                float(cv2.absdiff(gray, self.previous_gray).mean()) > 28):
            self.reset()
        self.uncertain_regions = []
        self.blocked_mask = np.zeros(gray.shape, bool)
        refresh = self.index - self.last_detection >= (self.detect_every if self.tracks else self.idle_every)
        if any(track["lost"] for track in self.tracks):
            refresh = True
        if self.previous_gray is not None and self.tracks and not np.array_equal(gray, self.previous_gray):
            if (motion_cache is not None and "maps" in motion_cache and
                    np.array_equal(self.previous_gray, motion_cache["previous"]) and
                    np.array_equal(gray, motion_cache["current"])):
                maps = motion_cache["maps"]
            else:
                maps = IncompleteClothingRepair._motion_maps(self.previous_gray, gray)
            for track in self.tracks:
                if track["lost"]:
                    continue
                previous_size = int(np.count_nonzero(track["mask"]))
                if previous_size:
                    projected_mask = cv2.remap(track["mask"].astype(np.uint8),
                                               maps[0], maps[1], cv2.INTER_NEAREST) > 0
                    self.blocked_mask |= projected_mask & ~maps[2]
                track["mask"] = warp_mask(track["mask"], self.previous_gray, gray, maps)
                if previous_size and np.count_nonzero(track["mask"]) < previous_size * .65:
                    self._lose(track, previous_size)
                    uncertain.add(id(track))
                    refresh = True
                    continue
                if previous_size:
                    flow_support[id(track)] = (track["mask"].copy(), maps[2])
                points = track["points"]
                new, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.previous_gray, gray, points, None, winSize=(31, 31), maxLevel=4)
                if new is None:
                    self._lose(track, previous_size)
                    uncertain.add(id(track))
                    refresh = True
                    continue
                back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
                    gray, self.previous_gray, new, None, winSize=(31, 31), maxLevel=4)
                if back is None:
                    self._lose(track, previous_size)
                    uncertain.add(id(track))
                    refresh = True
                    continue
                good = ((status.ravel() > 0) & (reverse_status.ravel() > 0) &
                        (np.linalg.norm(back - points, axis=2).ravel() < 1.5))
                before, after = points[good].reshape(-1, 2), new[good].reshape(-1, 2)
                matrix, inliers = (cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC,
                                                               ransacReprojThreshold=3)
                                   if len(before) >= 5 else (None, None))
                if matrix is None or int(inliers.sum()) < 5:
                    self._lose(track, previous_size)
                    uncertain.add(id(track))
                    refresh = True
                    continue
                scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
                projected = matrix[:, :2] @ track["center"] + matrix[:, 2]
                if (not .7 <= scale <= 1.35 or
                        np.linalg.norm(projected - track["center"]) > max(35, track["face_height"] * .6)):
                    self._lose(track, previous_size)
                    uncertain.add(id(track))
                    refresh = True
                    continue
                old_center = track["center"]
                track["center"] = projected
                track["velocity"] = track["center"] - old_center
                track["points"] = after[inliers.ravel() > 0].reshape(-1, 1, 2)
                track["face_height"] = float(np.clip(
                    track["face_height"] * np.clip(scale, .94, 1.06),
                    track["initial_height"] * .3, track["initial_height"] * 3))
                moments = cv2.moments(track["mask"].astype(np.uint8), binaryImage=True)
                if moments["m00"]:
                    track["garment_center"] = np.array([moments["m10"] / moments["m00"],
                                                         moments["m01"] / moments["m00"]], np.float32)
                elif track["garment_center"] is not None:
                    track["garment_center"] = matrix[:, :2] @ track["garment_center"] + matrix[:, 2]
        if refresh and self.index - self.last_detection >= 2:
            probabilities = self.models.scene_probabilities(small)
            self._observe(small, gray, probabilities, flow_support)
            self.last_detection = self.index
        self.previous_gray = gray
        self.index += 1
        changed = False
        for track in self.tracks:
            if track["lost"] or track["target"] is None or id(track) in uncertain:
                continue
            tracked_mask = track["mask"].copy()
            cx, cy = track["center"]
            extent = 1.8 * track["face_height"]
            tracked_mask[:, :max(0, int(cx - extent))] = False
            tracked_mask[:, min(tracked_mask.shape[1], int(cx + extent)):] = False
            tracked_mask[:max(0, int(cy + .4 * track["face_height"]))] = False
            mask = cv2.resize(tracked_mask.astype(np.uint8), (original.shape[1], original.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
            missing = _incomplete_fabric(original, mask, track["target"], allow_remembered=True)
            if np.count_nonzero(missing) < 40:
                continue
            fixed = inpaint_fabric_color(original, result, mask, missing, track["target"])
            changed |= not np.array_equal(fixed, result)
            result = fixed
        return result, changed


def match_face(feature, known, threshold=.60, margin=.10):
    """Return a unique confident identity, not merely the closest face."""
    if not known:
        return None
    feature = np.asarray(feature, np.float32)
    norm = float(np.linalg.norm(feature))
    if norm < 1e-6:
        return None
    scores = []
    for index, other in enumerate(known):
        other = np.asarray(other, np.float32)
        denominator = norm * float(np.linalg.norm(other))
        scores.append((float(np.dot(feature, other) / denominator) if denominator > 1e-6 else -1, index))
    scores.sort(reverse=True)
    if scores[0][0] < threshold or (len(scores) > 1 and scores[0][0] - scores[1][0] < margin):
        return None
    return scores[0][1]


class GarmentTracker:
    """Track face-associated garment colors in one sequential local video."""
    def __init__(self, models, detect_every=12, fps=24):
        self.models = models
        self.detect_every = max(1, int(detect_every))
        self.memory = GarmentMemory(max_gap=max(1, int(fps * 60)))
        self.previous_gray = None
        self.active = []
        self.index = 0

    def process(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 640.0 / max(height, width))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cut = (self.previous_gray is None or self.previous_gray.shape != gray.shape or
               float(cv2.absdiff(gray, self.previous_gray).mean()) > 28)
        if cut:
            self.active = []
        elif self.active:
            maps = _flow_maps(self.previous_gray, gray)
            for entry in self.active:
                entry["mask"] = warp_mask(entry["mask"], self.previous_gray, gray, maps)
                entry["history"] = [warp_mask(mask, self.previous_gray, gray, maps)
                                    for mask in entry["history"]]
        if cut or self.index % self.detect_every == 0:
            seen = []
            for face in self.models.faces(small):
                feature = self.models.feature(small, face)
                mask = self.models.mask(small, face)
                signature = garment_signature(gray, mask, face)
                candidate = initial_torso_color(small, mask, face)
                target = self.memory.target(feature, signature, candidate, self.index)
                if target is None:
                    continue
                index = match_face(feature, [entry["face"] for entry in self.active])
                prior = self.active[index] if index is not None else None
                history = ([prior["mask"]] + prior["history"][:1]) if prior else []
                mask = fuse_masks(mask, history)
                seen.append({"face": feature, "mask": mask, "history": history, "target": target})
            self.active = seen
        self.previous_gray = gray
        self.index += 1
        if not self.active:
            return frame, False
        masks = [cv2.resize(entry["mask"].astype(np.uint8), (width, height),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
                 for entry in self.active]
        overlap = np.sum(np.stack(masks), axis=0) > 1
        result = frame
        changed = False
        for entry, mask in zip(self.active, masks):
            mask &= ~overlap
            if np.any(mask):
                fixed = apply_color(result, mask, entry["target"])
                changed |= not np.array_equal(fixed, result)
                result = fixed
        return result, changed
