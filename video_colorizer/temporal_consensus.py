"""Local, bounded motion-matched majority-color stabilization after colorization."""
from collections import deque
import math
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from garment_masks import IncompleteClothingRepair


RADIUS = 4
LONG_OFFSETS = (8, 12)


def _small(frame):
    scale = min(1.0, 640 / max(frame.shape[:2]))
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame


def _prepare(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    texture = gray.astype(np.float32) - cv2.blur(gray.astype(np.float32), (9, 9))
    detail = cv2.blur(np.abs(texture), (9, 9))
    return gray, lab, texture, detail


def _chroma_norm(chroma):
    return np.sqrt(chroma[..., 0] ** 2 + chroma[..., 1] ** 2)


def consensus_repair(current, neighbors, prepared=None, require_two_sided=False):
    """Use strong two-sided consensus or weaker matching estimates within one shot."""
    gray, lab, texture, detail = _prepare(current) if prepared is None else prepared
    samples, validities, reliable_matches, sides = [], [], [], []
    for side, neighbor in neighbors:
        old_gray, old_lab, old_texture, old_detail = neighbor if isinstance(neighbor, tuple) else _prepare(neighbor)
        if float(cv2.absdiff(gray, old_gray).mean()) > 28:
            continue
        mx, my, valid = IncompleteClothingRepair._motion_maps(old_gray, gray)
        sampled = cv2.remap(old_lab, mx, my, cv2.INTER_LINEAR)
        valid &= np.abs(texture - cv2.remap(old_texture, mx, my, cv2.INTER_LINEAR)) <= 5
        mapped_gray = cv2.remap(old_gray, mx, my, cv2.INTER_LINEAR)
        mapped_detail = cv2.remap(old_detail, mx, my, cv2.INTER_LINEAR)
        reliable = (cv2.blur(cv2.absdiff(gray, mapped_gray), (7, 7)) <= 12)
        reliable &= np.abs(detail - mapped_detail) <= np.maximum(3, detail * .75)
        ab = (sampled[:, :, 1:] - 128) * np.clip(
            lab[:, :, 0] / np.maximum(sampled[:, :, 0], 1), .75, 1.25)[:, :, None]
        valid &= (_chroma_norm(ab) >= 8)
        samples.append(ab)
        validities.append(valid)
        reliable_matches.append(reliable)
        sides.append(side)
    if len(samples) < 2:
        return None
    colors = np.stack(samples)
    # Contiguous channel planes avoid repeatedly reducing interleaved chroma arrays.
    a = np.ascontiguousarray(colors[..., 0])
    b = np.ascontiguousarray(colors[..., 1])
    valid = np.stack(validities)
    reliable = np.stack(reliable_matches)
    best_count = np.zeros(gray.shape, np.int16)
    target = np.zeros((*gray.shape, 2), np.float32)
    supported_before = np.zeros(gray.shape, bool)
    supported_after = np.zeros(gray.shape, bool)
    reliable_before = np.zeros(gray.shape, bool)
    reliable_after = np.zeros(gray.shape, bool)
    reliable_count = np.zeros(gray.shape, np.int16)
    for candidate, allowed in zip(colors, valid):
        agrees = valid & (np.sqrt((a - candidate[..., 0]) ** 2 +
                                 (b - candidate[..., 1]) ** 2) <= 5) & allowed
        count = agrees.sum(axis=0)
        better = count > best_count
        mean = np.stack(((a * agrees).sum(axis=0), (b * agrees).sum(axis=0)), axis=2)
        mean /= np.maximum(count, 1)[:, :, None]
        target[better] = mean[better]
        supported_before[better] = agrees[np.array(sides) < 0].any(axis=0)[better]
        supported_after[better] = agrees[np.array(sides) > 0].any(axis=0)[better]
        reliable_agrees = agrees & reliable
        reliable_before[better] = reliable_agrees[np.array(sides) < 0].any(axis=0)[better]
        reliable_after[better] = reliable_agrees[np.array(sides) > 0].any(axis=0)[better]
        reliable_count[better] = reliable_agrees.sum(axis=0)[better]
        best_count[better] = count[better]
    current_ab = lab[:, :, 1:] - 128
    difference = _chroma_norm(target - current_ab)
    edges = cv2.dilate(cv2.Canny(gray, 35, 75), np.ones((3, 3), np.uint8))
    majority = ((best_count >= max(4, math.floor(len(samples) / 2) + 1)) &
                supported_before & supported_after)
    confident = (majority & (reliable_count >= max(4, math.floor(len(samples) / 2) + 1)) &
                 reliable_before & reliable_after)
    estimate = best_count >= 2
    if require_two_sided:
        estimate = confident
    mask = (estimate & (difference >= 12) & (difference <= 55) &
            (lab[:, :, 0] >= 20) & (lab[:, :, 0] <= 210) & (edges == 0))
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(mask) < 12:
        return None
    strength = np.where(confident, 1.0, np.where(majority, .7, .35)).astype(np.float32)
    return mask, target, current_ab, strength


def apply_consensus(frame, repair):
    if repair is None:
        return frame
    mask, target, sampled, strength = repair
    height, width = frame.shape[:2]
    mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    target = cv2.resize(target, (width, height))
    sampled = cv2.resize(sampled, (width, height))
    strength = cv2.resize(strength, (width, height))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    current = lab[:, :, 1:].astype(np.float32) - 128
    edges = cv2.dilate(cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 35, 75),
                       np.ones((3, 3), np.uint8))
    mask &= (_chroma_norm(current - sampled) <= 4) & (edges == 0)
    if not np.any(mask):
        return frame
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = (np.clip(distance / 3, 0, 1) * strength)[:, :, None]
    lab[:, :, 1:] = np.clip(128 + current + (target - current) * alpha, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    result[~mask] = frame[~mask]
    return result


def stabilized_frames(cap, cancel=lambda: False):
    """Use original frames from the local window and sparse longer-range references."""
    past = deque(maxlen=max(LONG_OFFSETS))
    pending = deque()
    previous_gray = None
    shot = 0
    while not cancel():
        while len(pending) <= max(LONG_OFFSETS):
            ok, frame = cap.read()
            if not ok:
                break
            small = _small(frame)
            prepared = _prepare(small)
            gray = prepared[0]
            if previous_gray is not None and float(cv2.absdiff(gray, previous_gray).mean()) > 28:
                shot += 1
            pending.append((frame, prepared, shot))
            previous_gray = gray
        if not pending:
            return
        frame, prepared, current_shot = pending.popleft()
        neighbors = [(-1, item[0]) for item in list(past)[-RADIUS:] if item[1] == current_shot]
        neighbors += [(1, item[1]) for item in list(pending)[:RADIUS] if item[2] == current_shot]
        local_repair = consensus_repair(None, neighbors, prepared=prepared)
        long_neighbors = []
        for offset in LONG_OFFSETS:
            if len(past) >= offset and past[-offset][1] == current_shot:
                long_neighbors.append((-1, past[-offset][0]))
            if len(pending) >= offset and pending[offset - 1][2] == current_shot:
                long_neighbors.append((1, pending[offset - 1][1]))
        long_repair = None
        if len(long_neighbors) == 2 * len(LONG_OFFSETS):
            long_repair = consensus_repair(None, long_neighbors, prepared=prepared,
                                           require_two_sided=True)
        if long_repair is not None and local_repair is not None:
            local_mask, local_target, current_ab, local_strength = local_repair
            long_mask, long_target, _, long_strength = long_repair
            use_long = long_mask & ~(local_mask & (local_strength == 1))
            local_target[use_long] = long_target[use_long]
            local_strength[use_long] = long_strength[use_long]
            local_repair = (local_mask | use_long, local_target, current_ab, local_strength)
        result = apply_consensus(frame, local_repair if local_repair is not None else long_repair)
        past.append((prepared, current_shot))
        yield result, not np.array_equal(frame, result), False


def stabilize_video(engine, source, destination, codec, progress=None, cancel=lambda: False):
    """Encode a verified candidate; the caller publishes it atomically."""
    from color_review import _encode_repaired_frames, ReviewPlan
    from engine import VideoColorizer
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for automatic color stabilization.")
    cap = VideoColorizer._open_capture(source)
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open the colorized video for stabilization.")
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count <= 0:
            raise RuntimeError("Could not determine colorized video timing.")
        plan = ReviewPlan(count, fps)
        plan.incomplete_clothing_frames = 0
        if progress:
            progress("Scanning and stabilizing colors", 0, count)
        frames = stabilized_frames(cap, cancel)
        scanned = 0
        first_change = None
        for item in frames:
            scanned += 1
            if progress:
                progress("Scanning and stabilizing colors", scanned, count)
            if item[1]:
                first_change = item
                break
        if cancel():
            raise RuntimeError("Automatic color stabilization was cancelled.")
        if first_change is None:
            if scanned != count:
                raise RuntimeError("Automatic stabilization did not process every video frame.")
            shutil.copyfile(source, destination)
            return plan

        def unchanged_prefix():
            # Decode, but do not rescan, the already verified unchanged prefix.
            prefix = VideoColorizer._open_capture(source)
            try:
                if not prefix.isOpened():
                    raise RuntimeError("Could not reopen video to save stabilized colors.")
                for _ in range(scanned - 1):
                    if cancel():
                        return
                    ok, frame = prefix.read()
                    if not ok:
                        raise RuntimeError("Could not decode the unchanged video prefix.")
                    yield frame, False, False
            finally:
                prefix.release()

        def encoded_frames():
            try:
                yield from unchanged_prefix()
                yield first_change
                yield from frames
            finally:
                frames.close()

        with tempfile.TemporaryDirectory(prefix="color-consensus-") as work:
            video = os.path.join(work, "video.nut")
            bitrate = max(500000, int(os.path.getsize(source) * 8 / (count / fps) * .95))
            changed, _, encoded = _encode_repaired_frames(
                engine, encoded_frames(), video, ffmpeg,
                engine._select_encoder(ffmpeg, codec), bitrate, width, height, fps,
                max(1, min(11, int(getattr(engine, "encoder_threads", 1)))), count, cancel,
                (lambda done: progress("Scanning and stabilizing colors", max(scanned, done), count))
                if progress else None)
            if cancel():
                raise RuntimeError("Automatic color stabilization was cancelled.")
            if encoded != count:
                raise RuntimeError("Automatic stabilization did not process every video frame.")
            plan.incomplete_clothing_frames = changed
            if changed == 0:
                shutil.copyfile(source, destination)
            else:
                if progress:
                    progress("Saving stabilized colorized video", 0, count)
                command = [ffmpeg, "-y", "-v", "error", "-i", video, "-i", source,
                           "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
                           "-map_metadata", "1", "-map_chapters", "1",
                           "-c", "copy", destination]
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    raise RuntimeError("Could not preserve audio/subtitles while saving stabilized video: " +
                                       result.stderr.decode("utf-8", "replace")[-1500:])
        return plan
    finally:
        cap.release()
