# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🏃 Follow motion - colours travel WITH moving things from frame to frame.

The colour stability step used to keep the previous frame's colour at the same place on the screen, so it only
helped where nothing moved; where something moved, the colour had to be guessed again - a red car could turn
slightly different reds as it drove across the picture. Here the previous frame's colours are first moved along
with the motion (OpenCV DIS optical flow, already part of the program - nothing to download), so the colour of a
moving thing is carried along with it. A forward/backward check and a brightness check make sure only places that
really match are carried over (things that appear from behind something get fresh colour)."""
import numpy as np

_DIS = {}


def _dis():
    import cv2
    if "d" not in _DIS:
        d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)   # measures real motion fully
        _DIS["d"] = d
    return _DIS["d"]


def _u8(L):
    return np.ascontiguousarray(np.clip(L / 100.0 * 255.0, 0, 255).astype(np.uint8))


def flows(prev_L, cur_L, work=256):
    """-> (backward flow cur->prev, forward flow prev->cur), each (H,W,2) float32. Measured on a copy of at most
    `work` pixels (fast) and scaled back up."""
    import cv2
    d = _dis()
    a, b = _u8(prev_L), _u8(cur_L)
    H, W = a.shape
    sc = min(1.0, work / max(H, W))
    if sc < 1:
        size = (max(8, int(W * sc)), max(8, int(H * sc)))
        a, b = cv2.resize(a, size, interpolation=cv2.INTER_AREA), cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    out = []
    for x, y in ((b, a), (a, b)):
        fl = d.calc(x, y, None)
        if sc < 1:
            fl = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR) / sc
        out.append(fl.astype(np.float32))
    return out[0], out[1]


def _remap(img, fl):
    import cv2
    H, W = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx, my = gx + fl[..., 0], gy + fl[..., 1]
    if img.ndim == 2:
        return cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([cv2.remap(c.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                     for c in img])


def warp_np(prev_ab, prev_L, cur_L, fb_tol=1.0):
    """prev_ab (2,H,W), prev_L / cur_L (H,W) 0..100 -> (prev colours moved to where things are now (2,H,W),
    prev brightness moved the same way (H,W), how reliable the move is per pixel 0..1 (H,W))."""
    back, fwd = flows(prev_L, cur_L)
    wab = _remap(prev_ab, back)
    wL = _remap(prev_L, back)
    # forward/backward check: following the flow there and back should end where it started
    fwd_at = np.stack([_remap(fwd[..., 0], back), _remap(fwd[..., 1], back)], -1)
    loop = np.hypot(back[..., 0] + fwd_at[..., 0], back[..., 1] + fwd_at[..., 1])
    valid = np.exp(-(loop / fb_tol) ** 2)
    return wab.astype(np.float32), wL.astype(np.float32), valid.astype(np.float32)


def warp(prev_ab, prev_L, cur_L):
    """Same for torch tensors (1,2,H,W) / (1,1,H,W) -> torch tensors on the same device."""
    import torch
    wab, wL, valid = warp_np(prev_ab[0].float().cpu().numpy(), prev_L[0, 0].float().cpu().numpy(),
                             cur_L[0, 0].float().cpu().numpy())
    dev = prev_ab.device
    return (torch.from_numpy(wab)[None].to(dev), torch.from_numpy(wL)[None, None].to(dev),
            torch.from_numpy(valid)[None, None].to(dev))
