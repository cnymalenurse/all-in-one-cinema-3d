"""Review & Fix: scan a finished colorized video and correct supported color issues locally."""
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import cv2
import numpy as np

ANALYSIS_SIZE = (160, 90)
CUT_THRESHOLD = 28.0          # mean gray change that marks a new shot
CAST_LIMIT = 5.0              # neutral-area color offset (Lab units) tolerated before it is fixed
CAST_MAX_FIX = 9.0
FLICKER_LIMIT = 2.5           # frame-to-frame chroma drift tolerated inside a shot
OVERSAT_P95 = 72.0            # 95th percentile of chroma that counts as oversaturated
SKIN_RANGE = (12.0, 72.0)     # natural face hue window (degrees in the Lab a/b plane)
SKIN_TARGET = 42.0
SKIN_MAX_TURN = 14.0
FACE_EVERY = 12


class ColorConsistencyTracker:
    """Track a locally stable color while motion and shading remain consistent."""
    def __init__(self):
        self.previous = []

    def reset(self):
        self.previous.clear()

    @staticmethod
    def _flow(source, target):
        return cv2.calcOpticalFlowFarneback(source, target, None, 0.5, 3, 21, 3, 5, 1.2, 0)

    def inspect(self, small):
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lab = _lab(small)
        gray_float = gray.astype(np.float32)
        texture = gray_float - cv2.blur(gray_float, (15, 15))
        tracked_lab = lab
        result = None
        if len(self.previous) == 2:
            if any(np.max(np.hypot(old_lab[:, :, 1] - 128.0,
                                   old_lab[:, :, 2] - 128.0)) < 5
                   for _, old_lab, _ in self.previous):
                self.previous.append((gray, lab, texture))
                self.previous.pop(0)
                return None
            height, width = gray.shape
            x, y = np.meshgrid(np.arange(width), np.arange(height))
            samples = []
            valid = np.ones(gray.shape, dtype=bool)
            same_previous_gray = np.array_equal(self.previous[0][0], self.previous[1][0])
            for index, (old_gray, old_lab, old_texture) in enumerate(self.previous):
                if index == 0 or not same_previous_gray:
                    flow = self._flow(gray, old_gray)
                    reverse = self._flow(old_gray, gray)
                    map_x = (x + flow[:, :, 0]).astype(np.float32)
                    map_y = (y + flow[:, :, 1]).astype(np.float32)
                    valid &= ((map_x >= 1) & (map_x < width - 1) &
                              (map_y >= 1) & (map_y < height - 1))
                    sampled_gray = cv2.remap(old_gray, map_x, map_y, cv2.INTER_LINEAR)
                    back = cv2.remap(reverse, map_x, map_y, cv2.INTER_LINEAR)
                    valid &= np.linalg.norm(flow + back, axis=2) <= 1.5
                    valid &= cv2.absdiff(gray, sampled_gray) <= 32
                    sampled_texture = cv2.remap(old_texture, map_x, map_y, cv2.INTER_LINEAR)
                    valid &= np.abs(texture - sampled_texture) <= 5
                sampled_lab = cv2.remap(old_lab, map_x, map_y, cv2.INTER_LINEAR)
                light_ratio = np.clip(
                    lab[:, :, 0] / np.maximum(sampled_lab[:, :, 0], 1), 0.5, 2.0
                )
                samples.append((sampled_lab[:, :, 1:] - 128.0) * light_ratio[:, :, None])
            current_ab = lab[:, :, 1:] - 128.0
            first_ab, second_ab = samples
            valid &= np.hypot(first_ab[:, :, 0], first_ab[:, :, 1]) >= 10
            valid &= np.hypot(second_ab[:, :, 0], second_ab[:, :, 1]) >= 10
            valid &= np.linalg.norm(first_ab - second_ab, axis=2) <= 4
            valid &= (lab[:, :, 0] >= 30) & (lab[:, :, 0] <= 210)
            edges = cv2.Canny(gray, 35, 75)
            edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
            valid &= edges == 0
            difference = np.linalg.norm(first_ab - current_ab, axis=2)
            valid &= difference <= 64
            target_ab = (first_ab + second_ab) * 0.5
            if np.any(valid):
                tracked_lab = lab.copy()
                tracked_lab[:, :, 1:][valid] = (target_ab + 128.0)[valid]
            mask = cv2.erode((valid & (difference >= 12)).astype(np.uint8),
                             np.ones((3, 3), np.uint8))
            if np.count_nonzero(mask) >= 40:
                result = (mask, target_ab - current_ab, current_ab)
        self.previous.append((gray, tracked_lab, texture))
        if len(self.previous) > 2:
            self.previous.pop(0)
        return result


def repair_color_consistency(original, corrected, repair):
    """Apply a tracked chroma correction without changing unrelated pixels."""
    if repair is None:
        return corrected
    mask, delta, sampled_ab = repair
    height, width = original.shape[:2]
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    delta = cv2.resize(delta, (width, height), interpolation=cv2.INTER_LINEAR)
    sampled_ab = cv2.resize(sampled_ab, (width, height), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 35, 75), np.ones((5, 5), np.uint8))
    original_lab = _lab(original)
    original_ab = original_lab[:, :, 1:] - 128.0
    mask = ((mask > 0) & (edges == 0) &
            (np.linalg.norm(original_ab - sampled_ab, axis=2) <= 4))
    if not np.any(mask):
        return corrected
    lab = _lab(corrected)
    lab[:, :, 1:] = np.clip(lab[:, :, 1:] + delta * mask[:, :, None], 0, 255)
    fixed = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    fixed[~mask] = corrected[~mask]
    return fixed


def _frames_with_lookahead(cap):
    """Keep only two future frames, so review can recover an initial color dropout."""
    pending = []
    while True:
        while len(pending) < 3:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
            pending.append((frame, small))
        if not pending:
            return
        frame, small = pending.pop(0)
        yield frame, small, [item[1] for item in pending]


def _future_missing_color_repair(small, future):
    """Use two agreeing future frames only for areas currently missing color."""
    if len(future) < 2:
        return None
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(future[0], cv2.COLOR_BGR2GRAY)
    last_gray = cv2.cvtColor(future[1], cv2.COLOR_BGR2GRAY)
    if (float(cv2.absdiff(gray, next_gray).mean()) > CUT_THRESHOLD or
            float(cv2.absdiff(next_gray, last_gray).mean()) > CUT_THRESHOLD):
        return None
    current_ab = _lab(small)[:, :, 1:] - 128.0
    future_ab = _lab(future[0])[:, :, 1:] - 128.0
    last_ab = _lab(future[1])[:, :, 1:] - 128.0
    missing = np.linalg.norm(current_ab, axis=2) < 5
    candidate = (missing & (np.linalg.norm(future_ab, axis=2) >= 10) &
                 (np.linalg.norm(last_ab, axis=2) >= 10) &
                 (np.linalg.norm(future_ab - last_ab, axis=2) <= 4))
    if np.count_nonzero(candidate) < 40:
        return None
    tracker = ColorConsistencyTracker()
    tracker.inspect(future[1])
    tracker.inspect(future[0])
    repair = tracker.inspect(small)
    if repair is None:
        return None
    mask, delta, sampled_ab = repair
    mask = mask & missing.astype(np.uint8)
    if np.count_nonzero(mask) < 40:
        return None
    return mask, delta, sampled_ab


def _repair_uncertain_garment(frame, corrected, small, future, regions):
    """Use agreeing future colors only within a reliably warped garment interior."""
    if not regions:
        return corrected, False
    repair = _future_missing_color_repair(small, future)
    if repair is None:
        return corrected, False
    mask, delta, sampled_ab = repair
    expected = sampled_ab + delta
    support = np.zeros(mask.shape, np.uint8)
    for garment, target in regions:
        interior = cv2.resize(garment.astype(np.uint8), (mask.shape[1], mask.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        interior = cv2.erode(interior, np.ones((3, 3), np.uint8))
        support |= ((interior > 0) & (np.linalg.norm(expected - target, axis=2) <= 8)).astype(np.uint8)
    fixed_small = cv2.resize(corrected, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)
    unmodified = np.linalg.norm((_lab(fixed_small)[:, :, 1:] - 128) - sampled_ab, axis=2) <= 2
    mask = mask & support & unmodified.astype(np.uint8)
    if np.count_nonzero(mask) < 12:
        return corrected, False
    fixed = repair_color_consistency(frame, corrected, (mask, delta, sampled_ab))
    return fixed, not np.array_equal(fixed, corrected)


def _lab(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def shimmer(previous_small, small):
    """Average frame-to-frame chroma change on areas that did not move (colors that should be still)."""
    g0 = cv2.cvtColor(previous_small, cv2.COLOR_BGR2GRAY).astype(np.int16)
    g1 = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
    still = np.abs(g0 - g1) < 4
    if int(still.sum()) < 200:
        return 0.0
    d = np.abs(_lab(small)[:, :, 1:] - _lab(previous_small)[:, :, 1:]).sum(axis=2)
    return float(d[still].mean())


def frame_stats(small_bgr):
    """Color statistics of one small frame: (mean a, mean b, neutral a, neutral b, p95 chroma, share of
    oversaturated pixels). a/b are centered on 0 (neutral gray)."""
    lab = _lab(small_bgr)
    a, b, light = lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0, lab[:, :, 0]
    chroma = np.hypot(a, b)
    neutral = (chroma < 22) & (light > 40) & (light < 225)
    if int(neutral.sum()) > 40:
        na, nb = float(a[neutral].mean()), float(b[neutral].mean())
    else:
        na = nb = 0.0
    return (float(a.mean()), float(b.mean()), na, nb,
            float(np.percentile(chroma, 95)), float((chroma > 80).mean()))


def _hue(a, b):
    return math.degrees(math.atan2(b, a)) % 360.0


class ShotPlan:
    def __init__(self, start, end):
        self.start, self.end = start, end
        self.issues = []
        self.skin_turn = 0.0
        self.skin_hue = None
        self.chroma_gain = 1.0
        self.deflicker = False
        self.color_consistency = False
        self.incomplete_clothing = False


class ReviewPlan:
    def __init__(self, frames, fps):
        self.frames, self.fps = frames, fps
        self.shots = []
        self.garment_frames = None
        self.incomplete_clothing_frames = None
        self.repair_workers = 1
        self.join_rebuilt = False
        self.shift_a = np.zeros(frames, np.float32)
        self.shift_b = np.zeros(frames, np.float32)
        self.gain = np.ones(frames, np.float32)

    def issue_count(self):
        return sum(len(s.issues) for s in self.shots)

    def has_fixes(self):
        return bool(self.issue_count())

    def summary(self):
        lines = [f"Reviewed {self.frames} frames in {len(self.shots)} shots; "
                 f"{self.issue_count()} supported color issue(s) found."]
        for shot in self.shots:
            for text in shot.issues:
                t0 = shot.start / max(self.fps, 1e-6)
                lines.append(f"  {t0:7.1f}s (frames {shot.start}-{shot.end}): {text}")
        lines.append("Some color changes can be corrected while matching areas remain visible. "
                     "Areas never colored and appearances in later shots may need manual correction.")
        if self.garment_frames is not None:
            lines.append(f"Automatic face-associated clothing treatment changed {self.garment_frames} frame(s). "
                         "Results are estimated and clothing or identity matches can be wrong.")
        if self.incomplete_clothing_frames is not None:
            lines.append(f"Automatic color inpainting changed {self.incomplete_clothing_frames} frame(s). "
                         "Uses color already visible on the same garment; preserves shading and protects "
                         "bright trim. Entirely gray garments and uncertain matches are left alone. "
                         "Patterns or intentional gray panels can be mistaken for missing color.")
        if self.join_rebuilt:
            lines.append("The fast join had a timestamp error; repaired shots were decoded and re-encoded "
                         "once to rebuild the video safely without repeating color repair.")
        return "\n".join(lines)


def _smooth(values, window):
    if len(values) < 3 or window < 3:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window, np.float32) / window, mode="valid")[:len(values)]


SHIMMER_LIMIT = 0.5


def build_plan(stats, cuts, faces, fps, shimmers=None):
    """stats: per-frame tuples; cuts: first frame of every shot; faces: {frame: [(hue, chroma), ...]}."""
    frames = len(stats)
    plan = ReviewPlan(frames, fps)
    arr = np.asarray(stats, np.float32).reshape(-1, 6) if frames else np.zeros((0, 6), np.float32)
    bounds = list(cuts) + [frames]
    window = max(3, int(round(fps)) | 1)
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        if e <= s:
            continue
        shot = ShotPlan(s, e - 1)
        seg = arr[s:e]
        n = e - s
        # 1. color cast in neutral areas (gray walls / clothes taking a tint)
        cast = np.median(seg[:, 2:4], axis=0)
        mag = float(np.hypot(*cast))
        if mag > CAST_LIMIT and n >= 6:
            fix = min(CAST_MAX_FIX, mag - CAST_LIMIT * 0.5) / mag
            plan.shift_a[s:e] -= cast[0] * fix
            plan.shift_b[s:e] -= cast[1] * fix
            shot.issues.append(f"color cast (neutral areas lean {mag:.1f} units) - balanced")
        # 2. flicker: the shot's average color jumping around from frame to frame
        if n >= 6:
            mean_ab = seg[:, 0:2]
            smooth = np.stack([_smooth(mean_ab[:, 0], window), _smooth(mean_ab[:, 1], window)], axis=1)
            dev = mean_ab - smooth
            worst = float(np.hypot(dev[:, 0], dev[:, 1]).max())
            if worst > FLICKER_LIMIT:
                plan.shift_a[s:e] -= dev[:, 0] * 0.85
                plan.shift_b[s:e] -= dev[:, 1] * 0.85
                shot.issues.append(f"color flicker (up to {worst:.1f} units) - steadied")
        # 3. oversaturation
        p95 = float(np.percentile(seg[:, 4], 90))
        if p95 > OVERSAT_P95:
            gain = max(0.7, OVERSAT_P95 / p95)
            plan.gain[s:e] *= gain
            shot.chroma_gain = gain
            shot.issues.append(f"oversaturated colors (p95 chroma {p95:.0f}) - toned down to {gain * 100:.0f}%")
        # 4. face / skin color outside the natural range
        hues = [(h, c) for f in range(s, e) for (h, c) in faces.get(f, ())]
        if len(hues) >= 2:
            h0 = float(np.median([h for h, _ in hues]))
            c0 = float(np.median([c for _, c in hues]))
            if c0 > 5 and not (SKIN_RANGE[0] <= h0 <= SKIN_RANGE[1]):
                turn = float(np.clip(SKIN_TARGET - h0, -SKIN_MAX_TURN, SKIN_MAX_TURN))
                shot.skin_turn, shot.skin_hue = turn, h0
                shot.issues.append(f"unnatural skin color (hue {h0:.0f} deg) - nudged {turn:+.0f} deg")
        if shimmers is not None and n >= 6 and float(np.median(shimmers[s + 1:e] if e - s > 1 else [0])) > SHIMMER_LIMIT:
            shot.deflicker = True
            shot.issues.append("pixel-level color shimmer on still areas - steadied frame to frame")
        plan.shots.append(shot)
    return plan


def analyze(video_path, progress_cb=None, cancel=lambda: False, incomplete_models=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the video for review.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        detector = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    except (AttributeError, cv2.error):
        detector = None       # no face detector in this OpenCV build: skin check is skipped
    stats, cuts, faces, shimmers, inconsistent_color_shots = [], [0], {}, [], set()
    incomplete_shots = set()
    clothing_repair = None
    turning_repair = None
    if incomplete_models is not None:
        from garment_masks import IncompleteClothingRepair, TurningGarmentRepair
        clothing_repair = IncompleteClothingRepair(incomplete_models, fps=fps)
        if callable(getattr(incomplete_models, "scene_probabilities", None)):
            turning_repair = TurningGarmentRepair(incomplete_models, fps=fps)
    color_tracker = ColorConsistencyTracker()
    previous = None
    previous_small = None
    last_clothing_detection = None
    index = 0
    try:
        if progress_cb:
            progress_cb(0, total)
        for frame, small, future in _frames_with_lookahead(cap):
            if cancel():
                break
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            motion = cv2.absdiff(gray, previous) if previous is not None else None
            if motion is not None and float(motion.mean()) > CUT_THRESHOLD:
                cuts.append(index)
                color_tracker.reset()
                last_clothing_detection = None
                if turning_repair is not None:
                    turning_repair.reset()
            previous = gray
            repair = color_tracker.inspect(small)
            if repair is None:
                repair = _future_missing_color_repair(small, future)
            if repair is not None:
                inconsistent_color_shots.add(cuts[-1])
            if clothing_repair is not None and cuts[-1] not in incomplete_shots:
                since_detection = (None if last_clothing_detection is None
                                   else index - last_clothing_detection)
                substantial_motion = (motion is not None and
                                      np.count_nonzero(motion > 25) >= motion.size * .2)
                if (since_detection is None or since_detection >= clothing_repair.detect_every or
                        substantial_motion and since_detection >= 6):
                    last_clothing_detection = index
                    if clothing_repair.find(frame):
                        incomplete_shots.add(cuts[-1])
                if turning_repair is not None and cuts[-1] not in incomplete_shots:
                    turning_changed = turning_repair.process(frame)[1]
                    if not turning_changed and turning_repair.uncertain_regions:
                        _, turning_changed = _repair_uncertain_garment(
                            frame, frame, small, future, turning_repair.uncertain_regions)
                    if turning_changed:
                        incomplete_shots.add(cuts[-1])
            stats.append(frame_stats(small))
            shimmers.append(0.0 if (previous_small is None or (cuts and cuts[-1] == index))
                            else shimmer(previous_small, small))
            previous_small = small
            if index % FACE_EVERY == 0 and detector is not None and not detector.empty():
                mid = cv2.resize(frame, (480, int(frame.shape[0] * 480 / frame.shape[1])))
                boxes = detector.detectMultiScale(cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY), 1.15, 6, minSize=(36, 36))
                found = []
                lab = _lab(mid)
                for (x, y, w, h) in boxes:
                    core = lab[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
                    a, b = float(core[:, :, 1].mean() - 128), float(core[:, :, 2].mean() - 128)
                    found.append((_hue(a, b), math.hypot(a, b)))
                if found:
                    faces[index] = found
            index += 1
            if progress_cb and index % 50 == 0:
                progress_cb(index, total)
    finally:
        cap.release()
    if cancel():
        return None
    if progress_cb:
        progress_cb(index, total)
    plan = build_plan(stats, cuts, faces, fps, shimmers)
    if clothing_repair is not None:
        plan.incomplete_clothing_frames = 0
    for shot in plan.shots:
        if shot.start in inconsistent_color_shots:
            shot.color_consistency = True
            shot.issues.append("possible local color inconsistency - repair attempted")
        if shot.start in incomplete_shots:
            shot.incomplete_clothing = True
            shot.issues.append("possible incomplete clothing color - same-garment patch repair attempted")
    return plan


def correct_frame(bgr, plan, index, shot):
    """Apply the plan to one full-size frame. Luminance is never touched."""
    sa, sb, gain = float(plan.shift_a[index]), float(plan.shift_b[index]), float(plan.gain[index])
    turn = shot.skin_turn if shot is not None else 0.0
    if abs(sa) < 0.05 and abs(sb) < 0.05 and abs(gain - 1.0) < 0.005 and not turn:
        return bgr
    lab = _lab(bgr)
    a, b = lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    if turn and shot.skin_hue is not None:
        chroma = np.hypot(a, b)
        hue = np.degrees(np.arctan2(b, a)) % 360.0
        diff = np.abs((hue - shot.skin_hue + 180.0) % 360.0 - 180.0)
        mask = np.clip(1.0 - diff / 30.0, 0, 1) * np.clip((chroma - 4.0) / 8.0, 0, 1)
        mask = cv2.GaussianBlur(mask, (0, 0), 3)
        angle = np.radians(turn) * mask
        a, b = a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)
    if gain != 1.0:
        chroma = np.hypot(a, b)
        scale = np.where(chroma > 40.0, 1.0 - (1.0 - gain) * np.clip((chroma - 40.0) / 30.0, 0, 1), 1.0)
        a, b = a * scale, b * scale
    a, b = a + sa, b + sb
    lab[:, :, 1] = np.clip(a + 128.0, 0, 255)
    lab[:, :, 2] = np.clip(b + 128.0, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _repair_frames(frames, plan, fps, incomplete_models=None, garment_models=None):
    """Keep all temporal state private to this stream, resetting it at each shot."""
    from engine import VideoColorizer
    color_tracker = ColorConsistencyTracker()
    clothing_repair = None
    turning_repair = None
    garment_tracker = None
    if incomplete_models is not None:
        from garment_masks import IncompleteClothingRepair, TurningGarmentRepair
        clothing_repair = IncompleteClothingRepair(incomplete_models, fps=fps)
        if callable(getattr(incomplete_models, "scene_probabilities", None)):
            turning_repair = TurningGarmentRepair(incomplete_models, fps=fps)
    if garment_models is not None:
        from garment_masks import GarmentTracker
        garment_tracker = GarmentTracker(garment_models, fps=fps)
    prev_gray = prev_fixed = None
    for index, frame, small, future, shot in frames:
        if shot is not None and index == shot.start:
            color_tracker.reset()
            if clothing_repair is not None:
                clothing_repair.reset()
            if turning_repair is not None:
                turning_repair.reset()
        repair = None
        if shot is not None and shot.color_consistency:
            repair = color_tracker.inspect(small)
            if repair is None and index + 2 <= shot.end:
                repair = _future_missing_color_repair(small, future)
        fixed = correct_frame(frame, plan, index, shot)
        if shot is not None and shot.color_consistency:
            fixed = repair_color_consistency(frame, fixed, repair)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if shot is not None and shot.deflicker else None
        if gray is not None and prev_gray is not None and index > shot.start:
            fixed = VideoColorizer._temporal_chroma_blend(prev_gray, gray, prev_fixed, fixed, 0.9)
        before_clothing = fixed
        clothing_changed = garment_changed = False
        if clothing_repair is not None and shot is not None and shot.incomplete_clothing:
            if turning_repair is not None:
                motion_cache = {}
                fixed, clothing_changed = clothing_repair.process(frame, fixed, motion_cache)
                fixed, turning_changed = turning_repair.process(frame, fixed, motion_cache)
                clothing_changed |= turning_changed
                if index + 2 <= shot.end and turning_repair.uncertain_regions:
                    fixed, recovered = _repair_uncertain_garment(
                        frame, fixed, small, future, turning_repair.uncertain_regions)
                    clothing_changed |= recovered
            else:
                fixed, clothing_changed = clothing_repair.process(frame, fixed)
        if garment_tracker is not None:
            fixed, garment_changed = garment_tracker.process(fixed)
        if turning_repair is not None and shot is not None and shot.incomplete_clothing:
            blocked = turning_repair.blocked_mask
            if blocked is not None and np.any(blocked):
                blocked = cv2.resize(blocked.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                                     interpolation=cv2.INTER_NEAREST) > 0
                if np.any(blocked):
                    fixed = fixed.copy()
                    fixed[blocked] = before_clothing[blocked]
                    if np.array_equal(fixed, before_clothing):
                        clothing_changed = garment_changed = False
        prev_gray, prev_fixed = gray, fixed
        yield fixed, clothing_changed, garment_changed


def _parallel_repair_workers(engine, plan, width, height, incomplete_models, garment_models):
    """Choose a bounded worker count; legacy identity matching must stay sequential."""
    if (garment_models is not None or len(plan.shots) < 2 or
            plan.frames < plan.fps * 5 or plan.frames < len(plan.shots) * plan.fps * .5 or
            incomplete_models is not None and not callable(getattr(incomplete_models, "clone_for_repair", None))):
        return 1
    if not hasattr(cv2, "CAP_PROP_N_THREADS") or not hasattr(engine, "_memory_available"):
        return 1
    expected = 0
    for shot in plan.shots:
        if shot.start != expected or shot.end < shot.start:
            return 1
        expected = shot.end + 1
    if expected != plan.frames:
        return 1
    cpu = min(12, max(1, int(getattr(engine, "cpu_thread_limit", 1))))
    workers = min(3, (cpu - 2) // 3, len(plan.shots))
    available = engine._memory_available()
    # Account for decoded lookahead, intermediate arrays, private models and encoders.
    required = workers * (width * height * 128 + 256 * 1024 ** 2)
    if workers < 2 or available is None or available < required:
        return 1
    return workers


def _encode_repaired_frames(engine, results, filename, ffmpeg, encoder, bitrate, width, height,
                            fps, threads, expected, cancel, progress_cb=None, low_delay=False):
    from engine import VideoColorizer
    command = [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", encoder]
    command += engine._encoder_options(encoder, bitrate)
    if low_delay and encoder != "ffv1":
        command += ["-bf", "0"]
    if encoder == "libx265":
        pools = str(threads - 1) if threads > 1 else "none"
        command += ["-x265-params", f"pools={pools}:frame-threads=1"]
    command += ["-threads", str(threads), "-pix_fmt", "bgr0" if encoder == "ffv1" else "yuv420p",
                filename]
    index = clothing_count = garment_count = 0
    with tempfile.TemporaryFile() as log:
        process = None
        encoder_error = None
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for fixed, clothing_changed, garment_changed in results:
                if cancel():
                    break
                try:
                    VideoColorizer._write_raw_frame(process.stdin, fixed)
                except OSError as exc:
                    encoder_error = exc
                    break
                clothing_count += int(clothing_changed)
                garment_count += int(garment_changed)
                index += 1
                if progress_cb and index % 25 == 0:
                    progress_cb(index)
        finally:
            try:
                results.close()
            finally:
                if process is not None:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                    code = process.wait()
        if not cancel():
            if code != 0 or encoder_error is not None:
                log.seek(0)
                detail = log.read().decode("utf-8", "replace")[-2000:]
                raise RuntimeError("FFmpeg failed while writing the fixed video:\n" + detail) from encoder_error
            if index != expected:
                raise RuntimeError(f"Finished-video repair read {index} of {expected} expected frames.")
    return clothing_count, garment_count, index


def _encode_repair_shots(engine, plan, input_path, filename, ffmpeg, encoder, bitrate,
                         width, height, fps, models, workers, cancel, progress_cb, stage_cb=None):
    """Encode whole shots concurrently; only the ordered encoded files are joined."""
    from engine import VideoColorizer
    stopped = threading.Event()
    local = threading.local()
    progress = queue.SimpleQueue()
    threads = max(1, (min(12, engine.cpu_thread_limit) - 2) // workers - 2)
    paths = [os.path.join(os.path.dirname(filename), f"shot_{index:06d}.nut")
             for index in range(len(plan.shots))]

    def cancelled():
        return stopped.is_set() or cancel()

    def run_shot(index):
        shot = plan.shots[index]
        cap = None
        try:
            if models is not None and shot.incomplete_clothing and not hasattr(local, "models"):
                local.models = models.clone_for_repair()
            cap = cv2.VideoCapture(input_path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            if not cap.isOpened():
                raise RuntimeError("Could not open a parallel repair video reader.")
            if shot.start and not cap.set(cv2.CAP_PROP_POS_FRAMES, shot.start):
                raise RuntimeError("Could not seek to a repair shot boundary.")
            if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != shot.start:
                raise RuntimeError("The repair reader could not locate the requested shot boundary.")

            def source():
                for offset, (frame, small, future) in enumerate(_frames_with_lookahead(cap)):
                    index = shot.start + offset
                    if cancelled() or index > shot.end:
                        break
                    yield index, frame, small, future, shot

            results = _repair_frames(source(), plan, fps, getattr(local, "models", None))
            return _encode_repaired_frames(
                engine, results, paths[index], ffmpeg, encoder, bitrate, width, height, fps,
                threads, shot.end - shot.start + 1, cancelled,
                lambda done: progress.put((index, done)), low_delay=True)
        finally:
            if cap is not None:
                cap.release()

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="review-fix") as pool:
        pending = {}
        counts = {}
        clothing_count = 0
        next_shot = 0
        try:
            while next_shot < len(plan.shots) or pending:
                while next_shot < len(plan.shots) and len(pending) < workers:
                    future = pool.submit(run_shot, next_shot)
                    pending[future] = next_shot
                    next_shot += 1
                done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    clothes, _, frames = future.result()
                    clothing_count += clothes
                    counts[index] = frames
                while True:
                    try:
                        index, frames = progress.get_nowait()
                    except queue.Empty:
                        break
                    counts[index] = max(counts.get(index, 0), frames)
                if progress_cb:
                    progress_cb(sum(counts.values()), plan.frames)
                if cancel():
                    return
        finally:
            stopped.set()
            for future in pending:
                future.cancel()
    if models is not None:
        plan.incomplete_clothing_frames = clothing_count
    concat_path = os.path.join(os.path.dirname(filename), "shots.txt")
    with open(concat_path, "w", encoding="utf-8") as stream:
        for path, shot in zip(paths, plan.shots):
            stream.write("file " + VideoColorizer._concat_quote(path) + "\n")
            # Concat uses microseconds; round cumulative boundaries to prevent drift.
            start_us = round(shot.start * 1_000_000 / fps)
            end_us = round((shot.end + 1) * 1_000_000 / fps)
            stream.write(f"duration {(end_us - start_us) / 1_000_000:.6f}\n")
    with tempfile.TemporaryFile() as log:
        result = subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", concat_path, "-map", "0:v:0",
             "-c:v", "copy", filename], stdout=subprocess.DEVNULL, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log.seek(0)
        bad_timestamps = False
        tail = b""
        for line in log:
            tail = (tail + line)[-4000:]
            if b"non-monotonic" in line.lower() or b"invalid dropping" in line.lower():
                bad_timestamps = True
    if cancel():
        return
    if result.returncode or bad_timestamps:
        plan.join_rebuilt = True
        if stage_cb:
            stage_cb("Rebuilding repaired video safely", 0, plan.frames)

        def decoded_shots():
            for path, shot in zip(paths, plan.shots):
                capture = VideoColorizer._open_capture(path)
                try:
                    if not capture.isOpened():
                        raise RuntimeError("Could not open an encoded repair shot for safe rebuilding.")
                    for _ in range(shot.end - shot.start + 1):
                        if cancel():
                            return
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError("An encoded repair shot was incomplete during safe rebuilding.")
                        yield frame, False, False
                    if capture.read()[0]:
                        raise RuntimeError("An encoded repair shot had extra frames during safe rebuilding.")
                finally:
                    capture.release()

        try:
            _encode_repaired_frames(
                engine, decoded_shots(), filename, ffmpeg, encoder, bitrate, width, height, fps,
                max(1, min(11, int(getattr(engine, "encoder_threads", 1)))), plan.frames, cancel,
                (lambda done: stage_cb("Rebuilding repaired video safely", done, plan.frames))
                if stage_cb else None, low_delay=True)
        except Exception as exc:
            raise RuntimeError(f"Could not safely rebuild the repaired shots: {exc}\n"
                               "Original join error:\n" + tail.decode("utf-8", "replace")) from exc


def apply_plan(engine, plan, input_path, output_path, codec="H264", progress_cb=None, cancel=lambda: False,
               garment_models=None, incomplete_models=None, stage_cb=None):
    """Re-render input_path with the plan applied (audio, subtitles and chapters are copied from the source)."""
    from engine import VideoColorizer
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    if (os.path.normcase(os.path.abspath(input_path)) == os.path.normcase(os.path.abspath(output_path)) or
            os.path.exists(output_path) and os.path.samefile(input_path, output_path)):
        raise ValueError("Choose a different file name for the corrected video.")
    cap = VideoColorizer._open_capture(input_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open the video for fixing.")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or plan.fps
    if garment_models is not None:
        plan.garment_frames = 0
    if incomplete_models is not None:
        plan.incomplete_clothing_frames = 0
    workers = _parallel_repair_workers(engine, plan, width, height, incomplete_models, garment_models)
    plan.repair_workers = workers
    duration = plan.frames / max(fps, 1e-6)
    bitrate = max(500000, int(os.path.getsize(input_path) * 8 / max(duration, 1.0) * 0.95))
    try:
        if progress_cb:
            progress_cb(0, plan.frames)
        encoder = engine._select_encoder(ffmpeg, codec)
        work = tempfile.mkdtemp(prefix="review_fix_")
    except BaseException:
        cap.release()
        raise
    video_only = os.path.join(work, "video.nut")
    try:
        if workers > 1:
            cap.release()
            _encode_repair_shots(engine, plan, input_path, video_only, ffmpeg, encoder, bitrate,
                                 width, height, fps, incomplete_models, workers, cancel, progress_cb, stage_cb)
        else:
            shot_of = np.zeros(plan.frames, np.int32)
            for k, shot in enumerate(plan.shots):
                shot_of[shot.start:shot.end + 1] = k

            def sequential_frames():
                for index, (frame, small, future) in enumerate(_frames_with_lookahead(cap)):
                    if cancel() or index >= plan.frames:
                        break
                    shot = plan.shots[shot_of[index]] if plan.shots else None
                    yield index, frame, small, future, shot

            results = _repair_frames(sequential_frames(), plan, fps, incomplete_models, garment_models)
            clothes, garments, _ = _encode_repaired_frames(
                engine, results, video_only, ffmpeg, encoder, bitrate, width, height, fps,
                max(1, min(11, int(getattr(engine, "encoder_threads", 1)))), plan.frames, cancel,
                (lambda done: progress_cb(done, plan.frames)) if progress_cb else None)
            if incomplete_models is not None:
                plan.incomplete_clothing_frames = clothes
            if garment_models is not None:
                plan.garment_frames = garments
        cap.release()
        if cancel():
            return None
        if progress_cb:
            progress_cb(plan.frames, plan.frames)
        mux = [ffmpeg, "-y", "-i", video_only, "-i", input_path, "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
               "-map_metadata", "1", "-map_chapters", "1", "-c:v", "copy", "-c:a", "copy", "-c:s", "copy",
               "-r", str(fps), "-movflags", "+faststart", output_path]
        if subprocess.call(mux, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) != 0:
            mux = [ffmpeg, "-y", "-i", video_only, "-i", input_path, "-map", "0:v:0", "-map", "1:a?",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                   "-r", str(fps), "-movflags", "+faststart", output_path]
            if subprocess.call(mux, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) != 0:
                raise RuntimeError("Could not combine the fixed video with the original audio.")
        return output_path
    finally:
        cap.release()
        shutil.rmtree(work)


def repair_stage_details(name, automatic=False):
    """Describe work actually performed in this stage and its conditional successor."""
    if name == "Checking automatic repair setup":
        return ("Checking the installed repair model without downloading anything.",
                "Colorizing the video, then Review & Fix")
    if name == "Preparing local repair model":
        return ("Checking and loading the installed color inpainting model.", "Scanning for color problems")
    if name == "Colorized video saved":
        return ("The colorized video is saved in your selected output folder.",
                "Automatic Review & Fix of that saved file" if automatic else "Completion confirmation")
    if name in ("Starting automatic Review & Fix", "Starting video review"):
        return ("Preparing to review the finished colorized video.", "Scanning for color problems")
    if name.startswith("Reviewing colors"):
        return ("Scanning shots for color drift, flicker and supported repair candidates.",
                "Repair detected issues, or save an unchanged fixed copy if none are found" if automatic else
                "Repair detected issues, or finish the report if no issues are found")
    if name == "Saving unchanged fixed copy":
        return ("No supported issues found; saving a separate fixed copy without re-encoding.",
                "Verifying the saved fixed copy")
    if name.startswith("Fixing colors"):
        return ("Applying supported color corrections within shot boundaries, preserving shading and detail.",
                "Joining and saving repaired video")
    if name.startswith("Joining and saving"):
        return ("Joining repaired shots in order and saving the video with its sound.",
                "Verifying repaired video" if automatic else "Final repair report and completion confirmation")
    if name == "Rebuilding repaired video safely":
        return ("The fast join had a timestamp problem; rebuilding from the repaired shots without repeating the repair.",
                "Saving the video with its sound, then verification" if automatic else
                "Saving the video with its sound, then the repair report")
    if name == "Verifying repaired video":
        return ("Checking readable frames, timing, dimensions, media streams and metadata before accepting repairs.",
                "Finish the repair report and confirm completion")
    if name == "Finishing automatic Review & Fix":
        return ("Saving the repair report and cleaning temporary work.", "Completion confirmation")
    return None


def review_and_fix(engine, input_path, output_path, codec="H264", progress_cb=None, cancel=lambda: False,
                   garment_models=None, incomplete_models=None):
    """Scan, then (only if something was wrong) re-render. Returns (plan, output path or None)."""
    plan = analyze(input_path, (lambda d, t: progress_cb("Reviewing colors", d, t)) if progress_cb else None,
                   cancel, incomplete_models)
    if plan is None or (not plan.has_fixes() and garment_models is None):
        return plan, None
    fixed = apply_plan(engine, plan, input_path, output_path, codec,
                       (lambda d, t: progress_cb(
                           f"Fixing colors ({plan.repair_workers} shot workers)"
                           if plan.repair_workers > 1 else "Fixing colors", d, t)) if progress_cb else None, cancel,
                       garment_models, incomplete_models, progress_cb)
    return plan, fixed
