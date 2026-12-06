# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Turbo engine - speeds up every tool by only doing heavy AI work where a frame needs it.

Algorithm (designed for All In One Cinema 3D Deluxe)
  1. Thumbnail  - every frame is reduced to a 64x36 grey thumbnail (microseconds on the GPU).
  2. Duplicates - if the thumbnail is (almost) identical to the previous frame, the frame is a
                  repeat (telecine / film-to-video transfers, animation "on twos", freeze frames):
                  the previous result is reused, no AI work at all.
  3. Motion gate- otherwise the thumbnail is compared to the last *keyframe* (the last frame the AI
                  actually processed). While the difference stays below the motion threshold the
                  scene is still, so slowly-changing AI results (depth for 3D, colour for the
                  colorizer) are reused; the picture itself is still processed at full quality.
                  A new keyframe is forced at every scene cut, when motion rises, and after a
                  maximum gap - so moving scenes always get full AI processing.
  4. Batch tune - the depth model is timed at a few batch sizes on real frames of the movie and
                  the fastest size that fits in video memory is used.
  5. HW decode  - input video is decoded by the GPU's video decoder (NVDEC / D3D11VA / QSV),
                  freeing the CPU for the pipeline.
"""
import time

import numpy as np

SPEED_MODES = {
    # reuse: max thumbnail change vs. keyframe (0..1 grey) that still counts as "still"
    # dup:   max change vs. previous frame that counts as a repeated frame
    # gap:   max number of frames between AI keyframes
    # Quality: the AI runs on every NEW frame; only exact repeats (e.g. the doubled frames of 24 -> 30 fps
    # pulldown, which differ by compression noise at most) reuse the previous result - identical picture.
    "Quality": dict(reuse=0.0, dup=0.0004, gap=2, hwdec=True, autotune=True,
                    desc="AI on every new frame (exact repeated frames reuse it - same picture). Maximum quality."),
    "Balanced": dict(reuse=0.004, dup=0.0008, gap=3, hwdec=True, autotune=True,
                     desc="Skips repeated frames and reuses AI results in very still shots. "
                          "No visible difference - recommended."),
    "Turbo": dict(reuse=0.012, dup=0.0012, gap=6, hwdec=True, autotune=True,
                  desc="Reuses AI results more aggressively in calm scenes. Fastest; "
                       "fast motion is still fully processed."),
}
DEFAULT_SPEED = "Balanced"

COMPUTE, REUSE, DUP = "compute", "reuse", "dup"


def thumbnail_torch(frame):
    """(3,H,W) 0..1 tensor -> 36x64 grey numpy thumbnail."""
    import torch.nn.functional as F
    g = (0.299 * frame[0:1] + 0.587 * frame[1:2] + 0.114 * frame[2:3])[None]
    return F.interpolate(g.float(), size=(36, 64), mode="area")[0, 0].cpu().numpy()


def small_batch(frames):
    """(B,3,H,W) 0..1 tensor -> (B,3,36,64) numpy thumbnails with ONE GPU->CPU transfer.
    Used for both scene-cut detection and the Turbo gate."""
    import torch.nn.functional as F
    return F.interpolate(frames.float(), size=(36, 64), mode="area").cpu().numpy()


def gray_np(small_rgb):
    """(3,36,64) numpy -> (36,64) grey, identical to thumbnail_torch."""
    return 0.299 * small_rgb[0] + 0.587 * small_rgb[1] + 0.114 * small_rgb[2]


class FrameGate:
    """Decides per frame: COMPUTE (run the AI), REUSE (reuse AI result) or DUP (reuse everything)."""

    def __init__(self, mode=DEFAULT_SPEED):
        self.cfg = SPEED_MODES.get(mode, SPEED_MODES[DEFAULT_SPEED])
        self.prev = None
        self.key = None
        self.gap = 0
        self.counts = {COMPUTE: 0, REUSE: 0, DUP: 0}

    def reset(self):
        self.prev = self.key = None
        self.gap = 0

    def decide(self, thumb, cut=False):
        c = self.cfg
        d_prev = float(np.abs(thumb - self.prev).mean()) if self.prev is not None else 1.0
        self.prev = thumb
        if cut or self.key is None or c["gap"] <= 1:
            out = COMPUTE
        elif d_prev <= c["dup"] and self.gap + 1 < 2 * c["gap"]:
            out = DUP          # true repeat (only compression noise differs); refreshed now and then
        elif self.gap + 1 < c["gap"] and float(np.abs(thumb - self.key).mean()) <= c["reuse"]:
            out = REUSE
        else:
            out = COMPUTE
        if out == COMPUTE:
            self.key, self.gap = thumb, 0
        else:
            self.gap += 1
        self.counts[out] += 1
        return out

    def report(self):
        n = sum(self.counts.values())
        if not n:
            return ""
        c = self.counts[COMPUTE]
        return (f"Turbo engine: AI ran on {c / n:.0%} of frames ({self.counts[DUP]} repeated frames, "
                f"{self.counts[REUSE]} still frames reused) - about {n / max(c, 1):.1f}x less AI work")


def autotune_batch(run, frames, candidates, log=print):
    """Time `run(batch)` for each batch size and return the fastest that works."""
    best, best_fps = candidates[0], 0.0
    for bs in candidates:
        if bs > len(frames):
            break
        batch = frames[:bs]
        try:
            run(batch)                      # warm-up (kernels, memory)
            t0 = time.time()
            reps = max(1, 8 // bs)
            for _ in range(reps):
                run(batch)
            fps = bs * reps / max(time.time() - t0, 1e-6)
        except Exception as e:              # out of memory etc.
            log(f"  batch {bs}: not possible ({type(e).__name__})")
            break
        log(f"  batch {bs}: {fps:.1f} frames/s")
        if fps > best_fps * 1.03:
            best, best_fps = bs, fps
    return best
