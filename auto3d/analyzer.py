# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Movie analysis and self-adjustment: letterbox detection, scene cuts, per-scene depth tuning."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import Preset


# ---------------------------------------------------------------- letterbox
def detect_letterbox(samples, thresh=0.07):
    """samples: list of uint8 (H,W,3). Returns crop (top, bottom, left, right) in pixels."""
    if not samples:
        return 0, 0, 0, 0
    lum = np.stack([s.astype(np.float32).mean(axis=2) / 255.0 for s in samples])  # N,H,W
    h, w = lum.shape[1:]
    row = np.percentile(lum, 98, axis=2).max(axis=0)   # brightest content in each row
    col = np.percentile(lum, 98, axis=1).max(axis=0)

    def edge(profile, n):
        a = 0
        while a < n * 0.3 and profile[a] < thresh:
            a += 1
        b = 0
        while b < n * 0.3 and profile[n - 1 - b] < thresh:
            b += 1
        # only count real bars; keep sizes even
        a = a - a % 2 if a > n * 0.02 else 0
        b = b - b % 2 if b > n * 0.02 else 0
        return a, b

    top, bottom = edge(row, h)
    left, right = edge(col, w)
    return top, bottom, left, right


# ---------------------------------------------------------------- scene cuts
class SceneCutDetector:
    def __init__(self, sensitivity=1.0):
        self.k = 1.0 / max(sensitivity, 0.1)   # >1 sensitivity lowers the thresholds
        self.prev_small = None
        self.prev_hist = None

    def is_cut_small(self, small):
        """Same test on a precomputed (3,36,64) numpy thumbnail (no GPU sync)."""
        hist = np.concatenate([np.histogram(small[c], bins=16, range=(0.0, 1.0))[0] for c in range(3)])
        hist = hist / max(hist.sum(), 1)
        return self._compare(small, hist)

    def _compare(self, small, hist):
        cut = False
        if self.prev_small is not None:
            pix = float(np.abs(small - self.prev_small).mean())
            hd = 0.5 * float(np.abs(hist - self.prev_hist).sum())
            k = self.k
            cut = (hd > 0.42 * k and pix > 0.07 * k) or hd > 0.62 * k or pix > 0.28 * k
        self.prev_small, self.prev_hist = small, hist
        return cut

    def is_cut(self, frame):
        """frame (3,H,W) tensor on any device."""
        small = F.interpolate(frame[None].float(), size=(36, 64), mode="area")[0].cpu().numpy()
        return self.is_cut_small(small)


# ---------------------------------------------------------------- per-frame stats
def _q(t, q):
    t = t.flatten()
    if t.numel() > 200_000:
        t = t[:: t.numel() // 200_000 + 1]
    return torch.quantile(t, q).item()


def frame_stats_batch(depth):
    """Stats for a whole batch (B,1,h,w) with ONE GPU->CPU transfer (downscaled first)."""
    b, _, h, w = depth.shape
    if h > 192:
        depth = F.interpolate(depth.float(), size=(192, max(8, int(192 * w / h))), mode="area")
    d = depth.float().cpu()
    return [frame_stats(d[i]) for i in range(b)]


def frame_stats(raw):
    """raw depth (1,h,w). Returns dict of robust statistics (raw units)."""
    d = raw[0].float()
    if d.shape[0] > 192:   # statistics don't need full resolution
        d = F.interpolate(d[None, None], size=(192, max(8, int(192 * d.shape[1] / d.shape[0]))),
                          mode="area")[0, 0]
    d = d.cpu()
    h, w = d.shape
    flat = d.flatten()
    if flat.numel() > 200_000:
        flat = flat[:: flat.numel() // 200_000 + 1]
    quantiles = torch.tensor((0.02, 0.98), dtype=flat.dtype, device=flat.device)
    lo, hi = torch.quantile(flat, quantiles).tolist()
    spread = max(hi - lo, 1e-6)
    center = d[int(h * 0.2):int(h * 0.85), int(w * 0.25):int(w * 0.75)]
    subject = _q(center, 0.65)
    sw = max(2, int(w * 0.04))
    edge_l = _q(d[:, :sw], 0.92)
    edge_r = _q(d[:, -sw:], 0.92)
    std = ((d - lo) / spread).clamp(0, 1).std().item()
    return dict(lo=lo, hi=hi, subject=subject, edge_l=edge_l, edge_r=edge_r, std=std)


# ---------------------------------------------------------------- global profile
class MovieProfile:
    """Movie-wide statistics from a sample pass, used to self-tune the effect."""

    def __init__(self, stats_list, crop):
        self.crop = crop
        if stats_list:
            spreads = [s["hi"] - s["lo"] for s in stats_list]
            stds = [s["std"] for s in stats_list]
            self.spread = float(np.median(spreads))
            self.std = float(np.median(stds))
        else:
            self.spread, self.std = 1.0, 0.25
        # flat-looking movies get a little boost, very deep ones a little less
        self.boost = float(np.clip(0.26 / max(self.std, 1e-3), 0.9, 1.2))

    def describe(self):
        t, b, l, r = self.crop
        bars = f"letterbox {t}/{b}px, pillarbox {l}/{r}px" if any(self.crop) else "no black bars"
        return f"{bars}; depth variation {self.std:.2f}; auto boost x{self.boost:.2f}"


# ---------------------------------------------------------------- adaptive params
def compute_params(window_stats, preset: Preset, profile: MovieProfile, width,
                   auto=True, strength=1.0, floating=True, manual_convergence=None, cine_pop=0.0):
    """window_stats: stats dicts for the frames around the current one (same scene).
    Returns dict of floats used by stereo.render_stereo."""
    lo = float(np.mean([s["lo"] for s in window_stats]))
    hi = float(np.mean([s["hi"] for s in window_stats]))
    spread = max(hi - lo, 1e-6)
    g = preset.gamma

    def norm(v):
        return float(np.clip((v - lo) / spread, 0, 1)) ** g

    budget = preset.depth_budget_pct / 100.0 * width * strength
    if auto:
        richness = float(np.clip((spread / max(profile.spread, 1e-6)) ** 0.5, 0.6, 1.15))
        std = float(np.mean([s["std"] for s in window_stats]))
        flat = float(np.clip(std / 0.2, 0.6, 1.0))   # close-ups / walls get gentler depth
        budget *= profile.boost * richness * flat
        subject = norm(float(np.mean([s["subject"] for s in window_stats])))
        conv = subject + preset.subject_offset
    else:
        conv = 0.65 + preset.subject_offset
    if manual_convergence is not None:
        conv = manual_convergence
    conv = float(np.clip(conv, 0.0, 1.0))

    pop_px = preset.popout_limit_pct / 100.0 * width * max(strength, 0.5)
    bg_px = preset.background_limit_pct / 100.0 * width * max(strength, 0.5)

    fw_l = fw_r = 0.0
    edge_l = norm(float(np.mean([s["edge_l"] for s in window_stats])))
    edge_r = norm(float(np.mean([s["edge_r"] for s in window_stats])))
    if auto and manual_convergence is None:
        # objects popping out at the frame edge are uncomfortable -> ease convergence a bit
        worst = max(edge_l, edge_r)
        if worst > conv:
            conv = min(0.95, conv + 0.25 * (worst - conv))
        # 🎬 cinematic pop-out (like a 3D film's stereographer): when the subject stands clearly in front of
        # everything at the frame edges, the screen plane moves back behind it so it comes OUT of the screen.
        # The frame edges always stay at or behind the screen (no edge-cut objects in front of the screen).
        if cine_pop > 0:
            gap = subject - worst
            if gap > 0.12:
                conv = max(worst, conv - float(cine_pop) * 0.6 * (gap - 0.12))
    if floating:
        fw_l = float(np.clip(budget * (edge_l - conv), 0, pop_px))
        fw_r = float(np.clip(budget * (edge_r - conv), 0, pop_px))

    return dict(lo=lo, spread=spread, budget_px=budget, convergence=conv, gamma=g,
                pop_px=pop_px, bg_px=bg_px, fw_left=fw_l, fw_right=fw_r)
