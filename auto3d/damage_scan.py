"""Optional local, full-video damage scan for conservative restoration."""
import hashlib
import sqlite3
import zlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import ffmpeg_io as fio
from .analyzer import SceneCutDetector


def _digest(frame):
    return hashlib.blake2b(frame.tobytes(), digest_size=16).digest()


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def _tensor(frame, device):
    if not frame.flags.writeable:
        frame = frame.copy()
    return torch.from_numpy(frame).to(device)


def _aligned(reference, current_gray):
    ref_gray = _gray(reference)
    flow = cv2.calcOpticalFlowFarneback(current_gray, ref_gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    reverse = cv2.calcOpticalFlowFarneback(ref_gray, current_gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    h, w = current_gray.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = x + flow[:, :, 0], y + flow[:, :, 1]
    valid = (mx >= 1) & (mx < w - 1) & (my >= 1) & (my < h - 1)
    back = cv2.remap(reverse, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid &= np.linalg.norm(flow + back, axis=2) < 0.8
    warped = cv2.remap(reference, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, valid


def _aligned_gpu(reference, current_gray, device):
    ref_gray = _gray(reference)
    flow = cv2.calcOpticalFlowFarneback(current_gray, ref_gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    reverse = cv2.calcOpticalFlowFarneback(ref_gray, current_gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    h, w = current_gray.shape
    flow = torch.from_numpy(flow).to(device)
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    mx, my = xx + flow[:, :, 0], yy + flow[:, :, 1]
    valid = (mx >= 1) & (mx < w - 1) & (my >= 1) & (my < h - 1)
    grid = torch.stack((mx * (2.0 / (w - 1)) - 1, my * (2.0 / (h - 1)) - 1), dim=-1)[None]
    reverse = torch.from_numpy(reverse).to(device).permute(2, 0, 1)[None]
    back = F.grid_sample(reverse, grid, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    valid &= torch.linalg.vector_norm(flow + back, dim=2) < 0.8
    ref = _tensor(reference, device).permute(2, 0, 1)[None].float()
    warped = F.grid_sample(ref, grid, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    return warped, valid


@torch.inference_mode()
def detect_dust(previous, current, following, strength=0.6, device=None):
    """Return a sparse, motion-matched candidate mask and its replacement pixels."""
    h, w = current.shape[:2]
    if strength <= 0 or min(h, w) < 24:
        return np.zeros((h, w), np.uint8), current
    gray = _gray(current)
    threshold = 30 - 12 * min(1.0, strength)
    if device is not None and str(device).startswith("cuda"):
        a, valid_before = _aligned_gpu(previous, gray, device)
        b, valid_after = _aligned_gpu(following, gray, device)
        c = _tensor(current, device).float()
        baseline = (a + b) * 0.5
        agree = torch.amax(torch.abs(a - b), dim=2) < 18
        residual = torch.mean(c - baseline, dim=2)
        candidate = ((torch.abs(residual) > threshold) & agree & valid_before & valid_after).cpu().numpy()
        replacement = baseline.clamp(0, 255).add(0.5).to(torch.uint8).cpu().numpy()
    else:
        before, valid_before = _aligned(previous, gray)
        after, valid_after = _aligned(following, gray)
        a = before.astype(np.float32)
        b = after.astype(np.float32)
        c = current.astype(np.float32)
        agree = np.max(np.abs(a - b), axis=2) < 18
        baseline = (a + b) * 0.5
        residual = np.mean(c - baseline, axis=2)
        candidate = (np.abs(residual) > threshold) & agree & valid_before & valid_after
        replacement = np.clip(baseline + 0.5, 0, 255).astype(np.uint8)
    candidate[:2, :] = candidate[-2:, :] = False
    candidate[:, :2] = candidate[:, -2:] = False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    mask = np.zeros((h, w), np.uint8)
    max_area = max(64, min(400, int(h * w * 0.0004)))
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        if area <= max_area and cw <= 30 and ch <= 30:
            mask[labels == label] = 255
    if np.count_nonzero(mask) > h * w * 0.01:
        mask[:] = 0
    return mask, replacement


def _thumbnail(frame):
    return cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0


class _SceneScratches:
    def __init__(self, width):
        self.positive = np.zeros(width, np.int32)
        self.negative = np.zeros(width, np.int32)
        self.count = 0
        self.motion = 0.0
        self.previous = None

    def add(self, frame):
        gray = _gray(frame).astype(np.float32)
        detail = gray - cv2.blur(gray, (9, 1))
        mean = detail.mean(axis=0)
        rows = (np.abs(detail) > 12).mean(axis=0)
        self.positive += (mean > 10) & (rows > 0.7)
        self.negative += (mean < -10) & (rows > 0.7)
        thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        if self.previous is not None:
            self.motion += float(np.abs(thumb - self.previous).mean())
        self.previous = thumb
        self.count += 1

    def columns(self, strength):
        if self.count < 8 or self.motion / max(1, self.count - 1) < 1.5 or strength <= 0:
            return np.zeros_like(self.positive, dtype=np.uint8)
        needed = max(0.8, 0.95 - 0.15 * strength)
        result = (np.maximum(self.positive, self.negative) >= self.count * needed).astype(np.uint8)
        result[:3] = 0
        result[-3:] = 0
        if result.sum() > max(3, len(result) * 0.01):
            result[:] = 0
        return result


def scan(info, database, dust_strength, scratch_strength, progress, stop, pre=None, size=None, crop=None,
         device=None, log=print):
    """Scan every frame, persisting exact frame identities and sparse candidate repairs."""
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE frames (number INTEGER PRIMARY KEY, digest BLOB NOT NULL, data BLOB)")
    db.execute("CREATE TABLE scenes (start INTEGER NOT NULL, end INTEGER NOT NULL, columns BLOB NOT NULL)")
    reader = fio.FrameReader(info, pre=pre, size=size, crop=crop)
    detector = SceneCutDetector()
    frames = []
    scene_start = 0
    scratches = None
    read_count = 0
    scan_device = None

    def store(index, current, mask, replacement):
        data = None
        if mask is not None and np.any(mask):
            indices = np.flatnonzero(mask).astype("<u4")
            colors = replacement.reshape(-1, 3)[indices]
            data = zlib.compress(indices.size.to_bytes(4, "little") + indices.tobytes() + colors.tobytes(), 1)
        db.execute("INSERT INTO frames VALUES (?, ?, ?)", (index, _digest(current), data))

    try:
        progress(stage="Scanning detailed damage", fraction=0,
                 activity="Mapping motion-matched dust candidates by scene.",
                 next_stage="Restore the scanned video")
        while True:
            if stop.is_set():
                raise InterruptedError("Stopped during detailed damage scan.")
            block = reader.read(4)
            if block is None:
                break
            for frame in block:
                frame = frame.copy()
                if read_count == 0:
                    if device is not None and str(device).startswith("cuda"):
                        free, _ = torch.cuda.mem_get_info(device)
                        needed = frame.shape[0] * frame.shape[1] * 180 + 1024 ** 3
                        if free >= needed:
                            scan_device = device
                            log("Detailed damage scan: GPU motion alignment and pixel comparisons; CPU optical flow.")
                        else:
                            log("Detailed damage scan: insufficient free GPU memory; using CPU for scan.")
                    else:
                        log("Detailed damage scan: CPU scan; no CUDA device selected.")
                cut = detector.is_cut_small(_thumbnail(frame))
                if scratches is None:
                    scratches = _SceneScratches(frame.shape[1])
                elif cut:
                    db.execute("INSERT INTO scenes VALUES (?, ?, ?)",
                               (scene_start, read_count - 1, zlib.compress(scratches.columns(scratch_strength).tobytes())))
                    scene_start = read_count
                    scratches = _SceneScratches(frame.shape[1])
                scratches.add(frame)
                frames.append((read_count, frame, cut))
                read_count += 1
                if len(frames) == 3:
                    p, c, n = frames
                    if c[2] or n[2]:
                        store(c[0], c[1], None, None)
                    else:
                        mask, replacement = detect_dust(p[1], c[1], n[1], dust_strength, scan_device)
                        store(c[0], c[1], mask, replacement)
                    frames.pop(0)
                elif read_count == 1:
                    store(0, frame, None, None)
                if read_count % 48 == 0:
                    db.commit()
                    progress(stage="Scanning detailed damage", fraction=min(1.0, read_count / max(info.frames, 1)),
                             frame=read_count, total=info.frames,
                             activity="Mapping motion-matched dust candidates by scene.",
                             next_stage="Restore the scanned video")
        if not read_count:
            raise RuntimeError("Detailed damage scan could not read any video frames.")
        if hasattr(reader, "proc") and reader.proc.wait(timeout=10) != 0:
            raise RuntimeError("Detailed damage scan could not decode the complete video.")
        if read_count > 1:
            last = frames[-1]
            store(last[0], last[1], None, None)
        db.execute("INSERT INTO scenes VALUES (?, ?, ?)",
                   (scene_start, read_count - 1, zlib.compress(scratches.columns(scratch_strength).tobytes())))
        db.commit()
        progress(stage="Scanning detailed damage", fraction=1, frame=read_count, total=read_count,
                 activity="Damage scan complete.", next_stage="Restore the scanned video")
        return read_count
    finally:
        reader.close()
        db.close()


class DamageMap:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.scenes = self.db.execute("SELECT start, end, columns FROM scenes ORDER BY start").fetchall()
        if not self.scenes:
            self.db.close()
            raise RuntimeError("Detailed damage map has no scenes.")
        self.scene_index = 0

    def read(self, index, frame):
        row = self.db.execute("SELECT digest, data FROM frames WHERE number=?", (index,)).fetchone()
        if row is None or row[0] != _digest(frame):
            raise RuntimeError("Detailed damage map does not match the video frame; restoration stopped.")
        while self.scene_index + 1 < len(self.scenes) and index > self.scenes[self.scene_index][1]:
            self.scene_index += 1
        start, end, raw_columns = self.scenes[self.scene_index]
        if not start <= index <= end:
            raise RuntimeError("Detailed damage map does not contain this scene.")
        columns = np.frombuffer(zlib.decompress(raw_columns), np.uint8).copy()
        if columns.size != frame.shape[1]:
            raise RuntimeError("Detailed damage map dimensions do not match the video.")
        if row[1] is None:
            return None, None, columns
        packed = zlib.decompress(row[1])
        count = int.from_bytes(packed[:4], "little")
        if len(packed) != 4 + count * 7:
            raise RuntimeError("Detailed damage map data is invalid.")
        indices = np.frombuffer(packed, dtype="<u4", count=count, offset=4)
        if np.any(indices >= frame.shape[0] * frame.shape[1]):
            raise RuntimeError("Detailed damage map coordinates are invalid.")
        colors = np.frombuffer(packed, np.uint8, count=count * 3, offset=4 + count * 4).reshape(-1, 3)
        mask = np.zeros(frame.shape[:2], np.uint8)
        replacement = np.zeros(frame.shape, np.uint8)
        mask.reshape(-1)[indices] = 255
        replacement.reshape(-1, 3)[indices] = colors
        return mask, replacement, columns

    def close(self):
        self.db.close()
