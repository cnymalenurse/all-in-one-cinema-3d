# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Live preview frames sent from the engines to the UI while a job runs (throttled)."""
import time

import numpy as np


# set to True while a full-screen comparison window is open -> sharper live frames
HIRES = False


def shrink(img, max_w=720):
    """Fast downscale for preview (no extra dependencies)."""
    if img is None:
        return None
    if HIRES:
        max_w = max_w * 8 // 3          # 720 -> 1920, 1280 -> 3413
    step = max(1, int(np.ceil(img.shape[1] / max_w)))
    return np.ascontiguousarray(img[::step, ::step])


def tensor_to_np(t):
    """(3,H,W) or (1,3,H,W) float 0..1 tensor -> uint8 HxWx3."""
    if t.dim() == 4:
        t = t[0]
    if str(t.dtype) == "torch.uint8":          # already 0..255
        return t.detach().permute(1, 2, 0).contiguous().cpu().numpy()
    return (t.detach().float().clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


class LiveFeed:
    """Call feed(before_fn, after_fn) for every frame; images are only produced every `every` seconds."""

    def __init__(self, progress, every=1.5):
        self.progress = progress
        self.every = every
        self.last = 0.0

    def __call__(self, before_fn, after_fn, frame=None):
        if not self.progress:
            return
        now = time.time()
        if now - self.last < self.every:
            return
        self.last = now
        try:
            b = before_fn()
            a = after_fn()
            self.progress(preview=(shrink(b), shrink(a, 1280 if a.shape[1] > 2 * b.shape[1] - 4 else 720)),
                          preview_frame=frame)
        except Exception:
            pass
