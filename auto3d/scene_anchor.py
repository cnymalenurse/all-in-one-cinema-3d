# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚓ Scene anchor - each scene is coloured from its best frame, and the rest of the scene follows it.

Colour models guess each frame again, so within one shot the colours can slowly wander (a wall drifts from cream
to grey to pink over 30 seconds). Here, at the start of every scene, the frame the colour models are MOST sure of
(of the first ones) becomes the scene's anchor: its colour at each brightness is remembered. The following frames
of that scene are gently pulled back toward the anchor's colours - only the overall colour at each brightness, so
moving things, new things entering the picture and local detail keep their own colour. After a scene cut a new
anchor is chosen. (Works together with 🏃 follow motion, which carries colours along with moving things, and with
📍 colour pins / 🎬 per-scene references, which still win where you set them.)"""
import numpy as np

BINS = 10                  # brightness bands
LOOK = 12                  # the best frame of the first 12 of a scene becomes its anchor
PULL = 0.5                 # how strongly frames are pulled back toward the anchor
MAX_SHIFT = 10.0           # at most this much colour change (Lab a/b units) - new things keep their colour
MIN_PIXELS = 0.02          # a brightness band must cover this much of the picture in both frames


def stats(L, ab):
    """L (H,W) 0..100, ab (2,H,W) -> (BINS,3): mean a, mean b, share of pixels per brightness band."""
    L = np.asarray(L, np.float32)
    lb = np.clip((L / 100.0 * BINS).astype(int), 0, BINS - 1).ravel()
    n = np.bincount(lb, None, BINS).astype(np.float64)
    a = np.bincount(lb, np.asarray(ab[0], np.float64).ravel(), BINS)
    b = np.bincount(lb, np.asarray(ab[1], np.float64).ravel(), BINS)
    tot = max(1.0, n.sum())
    return np.stack([a / np.maximum(n, 1), b / np.maximum(n, 1), n / tot], -1)


class Anchor:
    def __init__(self, pull=PULL, look=LOOK):
        self.pull, self.look = pull, look
        self.reset()

    def reset(self):
        self.ref, self.ref_unsure, self.since = None, None, 0

    def apply(self, L, ab, cut=False, unsure=None):
        """L (H,W), ab (2,H,W) numpy -> ab steered toward the scene's anchor (or ab itself for the anchor frame)."""
        if cut:
            self.reset()
        self.since += 1
        u = 0.5 if unsure is None else float(unsure)
        if self.ref is None or (self.since <= self.look and u < self.ref_unsure - 0.02):
            self.ref, self.ref_unsure = stats(L, ab), u          # a surer frame early in the scene: new anchor
            return ab
        cur = stats(L, ab)
        ok = (cur[:, 2] >= MIN_PIXELS) & (self.ref[:, 2] >= MIN_PIXELS)
        if not ok.any():
            return ab
        d = np.clip(self.ref[:, :2] - cur[:, :2], -MAX_SHIFT, MAX_SHIFT) * ok[:, None] * self.pull
        # smooth per pixel: interpolate the band shifts by brightness (no steps between bands)
        centers = (np.arange(BINS) + 0.5) * (100.0 / BINS)
        Lf = np.asarray(L, np.float32)
        da = np.interp(Lf, centers, d[:, 0]).astype(np.float32)
        db = np.interp(Lf, centers, d[:, 1]).astype(np.float32)
        return np.stack([ab[0] + da, ab[1] + db]).astype(np.float32)
