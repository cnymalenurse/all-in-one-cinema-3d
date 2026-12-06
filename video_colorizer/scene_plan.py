"""Scene-specific preferences bound to one exact local source video."""
import math

from scene_classifier import LOOKS


def build(source_digest, fps, total_frames, ranges, choices):
    """Create a plan from automatic predictions or explicit user choices."""
    entries = []
    for scene in ranges:
        look = choices.get(scene.index, "unchanged")
        if look != "unchanged":
            entries.append({"start": int(scene.start_frame), "end": int(scene.end_frame), "look": look})
    return {"source_digest": source_digest, "fps": float(fps),
            "total_frames": int(total_frames), "ranges": entries}


def validate(plan, source_digest, fps, total_frames, scene_ranges):
    if not isinstance(plan, dict) or plan.get("source_digest") != source_digest:
        raise ValueError("The scene plan belongs to a different or changed video. Scan it again.")
    if type(plan.get("total_frames")) is not int or plan["total_frames"] != total_frames:
        raise ValueError("The scene plan does not match the video's frame count.")
    try:
        planned_fps = float(plan["fps"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("The scene plan has an invalid frame rate.")
    if not math.isfinite(planned_fps) or abs(planned_fps - fps) > .001:
        raise ValueError("The scene plan does not match the video's frame rate.")
    entries = plan.get("ranges")
    if not isinstance(entries, list):
        raise ValueError("The scene plan has invalid ranges.")
    allowed = {(s.start_frame, s.end_frame) for s in scene_ranges}
    previous_end = -1
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("The scene plan contains an invalid entry.")
        start, end, look = item.get("start"), item.get("end"), item.get("look")
        if (type(start) is not int or type(end) is not int or
                start <= previous_end or start < 0 or end < start or end >= total_frames or
                (start, end) not in allowed or not isinstance(look, str) or look not in LOOKS):
            raise ValueError("The scene plan has an invalid, overlapping or unrecognized range.")
        previous_end = end
    return plan


def look_for(plan, frame):
    if not plan:
        return None
    for item in plan["ranges"]:
        if item["start"] <= frame <= item["end"]:
            return LOOKS[item["look"]]
        if item["start"] > frame:
            break
    return None


def boundaries(plan, total):
    values = {0, total}
    if plan:
        for item in plan["ranges"]:
            values.add(min(total, item["start"]))
            values.add(min(total, item["end"] + 1))
    return sorted(values)


def verify_matching_timeline(source_path, processed_path, fps, total_frames,
                             progress=None, cancelled=None, open_capture=None):
    """Reject an intermediate unless every frame still resembles the source at the same time."""
    import cv2
    import numpy as np

    open_capture = open_capture or cv2.VideoCapture
    source, processed = open_capture(source_path), open_capture(processed_path)
    try:
        if not source.isOpened() or not processed.isOpened():
            raise RuntimeError("Could not open both videos to verify the scene plan.")
        for capture in (source, processed):
            rate = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(rate) or abs(rate - fps) > .001:
                raise RuntimeError("The intermediate video's frame rate differs from the scene plan.")
        for number in range(total_frames):
            if cancelled and cancelled():
                raise RuntimeError("Scene plan timing verification cancelled.")
            ok_a, a = source.read()
            ok_b, b = processed.read()
            if not ok_a or not ok_b:
                raise RuntimeError("A video ended before scene plan timing could be verified.")
            a = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (64, 36),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            b = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (64, 36),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            mean_a, mean_b = float(a.mean()), float(b.mean())
            a -= mean_a
            b -= mean_b
            norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if min(norm_a, norm_b) < 4 * math.sqrt(a.size):
                matched = abs(mean_a - mean_b) <= 16 and max(norm_a, norm_b) < 8 * math.sqrt(a.size)
            else:
                matched = float(np.sum(a * b) / (norm_a * norm_b)) >= .92
            if not matched:
                raise RuntimeError("The restored video does not match the reviewed source at frame %d; "
                                   "the scene plan was not applied." % number)
            if progress and (number % 50 == 0 or number + 1 == total_frames):
                progress(number + 1, total_frames)
        if source.read()[0] or processed.read()[0]:
            raise RuntimeError("A video contains more frames than the scene plan reports.")
    finally:
        source.release()
        processed.release()
