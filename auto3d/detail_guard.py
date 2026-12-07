# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🛡 Detail guard for Restore: compares every restored frame with the original and gives back what the
clean-up should not have changed.

* Distortion repair - where the restored picture's shapes (blurred luminance) differ clearly from the original,
  and the original is confirmed by a neighbouring frame, the original's shapes are put back.
* Detail return - fine texture the AI smoothed away comes back, but only texture that is also in a neighbouring
  frame: real detail stays from frame to frame, film grain, dust and dirt do not. The finest (grain-sized) scale
  is never copied back.
* Areas that Restore repaired on purpose (dust, specks, scratches) are excluded, so the damage does not return.

Only luminance is corrected (the same amount is added to R, G and B), so colour from the colorizer is kept."""
import math

import torch
import torch.nn.functional as F

_KERNELS = {}


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _kernel(sigma, device, dtype):
    key = (round(sigma, 3), str(device), dtype)
    k = _KERNELS.get(key)
    if k is None:
        r = max(1, int(math.ceil(3 * sigma)))
        t = torch.arange(-r, r + 1, device=device, dtype=dtype)
        k = torch.exp(-(t * t) / (2 * sigma * sigma))
        k = k / k.sum()
        _KERNELS[key] = k
    return k


def blur(x, sigma):
    """Separable Gaussian blur of a (N,1,H,W) map, edges replicated."""
    k = _kernel(sigma, x.device, x.dtype)
    r = (k.numel() - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def _mad(x):
    step = max(1, int(math.sqrt(x.numel() / 65_536)))     # ~65k samples are plenty for a noise level
    x = x[..., ::step, ::step]
    return float((x - x.median()).abs().median()) * 1.4826


def _grow(m, size):
    m = F.max_pool2d(m, size, stride=1, padding=size // 2)
    return F.avg_pool2d(m, size, stride=1, padding=size // 2).clamp(0, 1)


def damage_mask(cleaned, toned, threshold=0.015):
    """Where the dust / scratch repair changed the frame on purpose (1 = keep the repair)."""
    m = ((luma(cleaned) - luma(toned)).abs() > threshold).float()
    return _grow(m, 5)


@torch.no_grad()
def guard(y, ref, prev, nxt, damage, strength):
    """y: restored (1,3,H,W); ref: original after brightness fixes, before dust/scratch repair (1,3,h,w);
    prev / nxt: neighbouring originals at ref's size, or None (scene cut / no neighbour); damage: (1,1,h,w).
    Returns (corrected y, fraction of the picture that was corrected)."""
    if strength <= 0:
        return y, 0.0
    strength = float(min(1.0, strength))
    h, w = ref.shape[-2:]
    ys = y if y.shape[-2:] == (h, w) else F.interpolate(y, size=(h, w), mode="area")
    lr, ly = luma(ref).float(), luma(ys).float()
    nbrs = [luma(v).float() for v in (prev, nxt) if v is not None and v.shape[-2:] == (h, w)]
    if not nbrs:          # nothing to confirm details with: only gross distortions are repaired, gently
        nbrs, strength, lone = [lr], strength * 0.5, True
    else:
        lone = False
    nbrs = [v - v.mean() + lr.mean() for v in nbrs]      # ignore flicker between frames
    two = len(nbrs) == 2
    L = torch.cat([lr, ly] + nbrs, 0)                    # all blurs in one batched pass
    b07, b12, b40 = blur(L, 0.7), blur(L, 1.2), blur(L, 4.0)
    gr, gy, gp, gn = b12[0:1], b12[1:2], b12[2:3], b12[-1:]

    # grain level of this frame (finest scale of the original)
    noise = max(0.004, 1.15 * _mad(lr - b07[0:1]))
    keep = 1.0 - damage.float()

    # 1) distortion: shapes moved / smeared / invented (works in moving areas too)
    tau = max(0.03, 1.5 * noise)
    motion = torch.minimum((gr - gp).abs(), (gr - gn).abs())
    seen = (motion < max(0.04, tau)).float()
    diff = gr - gy
    ws = ((diff.abs() - tau) / tau).clamp(0, 1) * seen * keep
    ws = _grow(ws, 3) * strength

    # 2) texture: where the picture is still, the original's texture is rebuilt from the median of three
    #    frames - lasting detail survives, one-frame grain / dust / dirt don't
    B = b07 - b40
    br, by, bp, bn = B[0:1], B[1:2], B[2:3], B[-1:]
    if two and not lone:
        bm = torch.maximum(torch.minimum(br, bp), torch.minimum(torch.maximum(br, bp), bn))
    else:
        bm = 0.5 * (br + bp)
    mtol = max(0.01, 0.6 * noise)
    steady = torch.exp(-(motion / mtol) ** 2)
    steady = F.avg_pool2d(steady, 5, stride=1, padding=2)
    wd = steady * keep * (0.0 if lone else strength)
    detail = ((bm - by) * wd).clamp(-0.12, 0.12)

    corr = detail + (1 - wd) * ws * diff
    if corr.shape[-2:] != y.shape[-2:]:
        corr = F.interpolate(corr, size=y.shape[-2:], mode="bicubic", align_corners=False)
    out = (y + corr.to(y.dtype)).clamp(0, 1)
    return out, float((ws > 0.05).float().mean())
