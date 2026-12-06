# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🚫 Logo / watermark removal (like HitPaw's watermark remover and AVCLabs' object removal).

find_logo() looks for a TV-channel logo or watermark by itself: something that stays exactly in place (and has
sharp edges) while the picture around it changes, in a corner area of the frame where such logos sit. The box
is then filled from its surroundings on every frame by FFmpeg's 'delogo' filter (it interpolates the pixels just
outside the box), during decoding - before the clean-up and the AI, so nothing else is touched."""
import numpy as np

PAD = 6                      # extra pixels around the logo (soft edges, slight shake)
SAMPLES = 40


def find_logo(path, frames=None, log=print):
    """-> [x, y, w, h] in the video's own pixels, or None when no clear static logo is found."""
    from . import ffmpeg_io as fio
    if frames is None:
        info = fio.probe(path)
        times = [info.duration * (0.05 + 0.9 * i / (SAMPLES - 1)) for i in range(SAMPLES)]
        frames = [f for f in fio.read_frames_at(info, times, workers=6) if f is not None]
    if len(frames) < 8:
        return None
    h, w = frames[0].shape[:2]
    g = np.stack([f.astype(np.float32).mean(2) for f in frames if f.shape[:2] == (h, w)])     # (n,h,w)
    if g.shape[0] < 8:
        return None
    std = g.std(0)                                                        # how much each pixel changes
    gx = np.abs(np.diff(g, axis=2, prepend=g[:, :, :1]))
    gy = np.abs(np.diff(g, axis=1, prepend=g[:, :1, :]))
    edge = (gx + gy).mean(0)                                             # edges that are always there
    picture_change = float(np.median(std))
    if picture_change < 4.0:                                             # a still image: can't tell
        return None
    static = (std < max(2.5, picture_change * 0.18)) & (edge > max(12.0, np.percentile(edge, 90)))
    zone = np.zeros((h, w), bool)                                        # corners / edges where logos sit
    bh, bw = int(h * 0.3), int(w * 0.3)
    zone[:bh, :bw] = zone[:bh, -bw:] = zone[-bh:, :bw] = zone[-bh:, -bw:] = True
    static &= zone
    if static.sum() < max(30, h * w * 0.00015):
        return None
    best = None
    for ys, xs in _corners(static, bh, bw, h, w):                        # the strongest corner wins
        m = static[ys, xs]
        n = int(m.sum())
        if best is None or n > best[0]:
            best = (n, ys, xs, m)
    n, ys, xs, m = best
    if n < max(30, h * w * 0.00015):
        return None
    rows, cols = np.where(m)
    # ignore stray pixels: the box covers the dense middle 96 % of the static pixels
    y0, y1 = np.percentile(rows, [2, 98]).astype(int) + ys.start
    x0, x1 = np.percentile(cols, [2, 98]).astype(int) + xs.start
    x0, y0 = max(1, x0 - PAD), max(1, y0 - PAD)
    x1, y1 = min(w - 2, x1 + PAD), min(h - 2, y1 + PAD)
    bw_, bh_ = x1 - x0 + 1, y1 - y0 + 1
    if bw_ < 8 or bh_ < 6 or bw_ * bh_ > w * h * 0.06:                  # too small to matter / too big for a logo
        return None
    box = [int(x0), int(y0), int(bw_), int(bh_)]
    log(f"🚫 Logo found at x {box[0]}, y {box[1]}, {box[2]}x{box[3]} pixels.")
    return box


def _corners(mask, bh, bw, h, w):
    return [(slice(0, bh), slice(0, bw)), (slice(0, bh), slice(w - bw, w)),
            (slice(h - bh, h), slice(0, bw)), (slice(h - bh, h), slice(w - bw, w))]


def delogo_filter(box, width=None, height=None):
    """[x, y, w, h] -> FFmpeg 'delogo' filter text (kept 1 pixel inside the frame, as delogo requires)."""
    if not box:
        return ""
    x, y, w, h = (int(v) for v in box)
    x, y = max(1, x), max(1, y)
    if width:
        w = min(w, int(width) - 1 - x)
    if height:
        h = min(h, int(height) - 1 - y)
    if w < 2 or h < 2:
        return ""
    return f"delogo=x={x}:y={y}:w={w}:h={h}"


def preview_image(frame, box):
    """The frame with the found box drawn on it (for the confirmation window)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    if box:
        x, y, w, h = box
        d = ImageDraw.Draw(im)
        for k in range(3):
            d.rectangle([x - k, y - k, x + w + k, y + h + k], outline=(239, 68, 68))
    return im
