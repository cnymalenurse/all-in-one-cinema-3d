# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Depth-image-based rendering (DIBR): turn a frame + depth into left/right eye views on the GPU."""
import torch
import torch.nn.functional as F


def _gauss_kernel(radius, device):
    sigma = max(radius / 2.0, 0.5)
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def blur(x, radius):
    if radius <= 0:
        return x
    k = _gauss_kernel(radius, x.device)
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, kx, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    return F.conv2d(x, ky, groups=c)


def refine_depth(norm_depth, dilate=2, smooth=2):
    """Grow foreground edges slightly (so they stay sharp and the background gets
    stretched into the gaps instead) and smooth out depth noise."""
    d = norm_depth
    if dilate > 0:
        k = dilate * 2 + 1
        d = F.max_pool2d(d, kernel_size=k, stride=1, padding=dilate)
    return blur(d, smooth)


def soft_limit(x, pos_limit, neg_limit):
    """Linear in the middle, smooth roll-off near the limits (per-sample tensors (B,1,1,1))."""
    out = x.clone()
    for lim, sign in ((pos_limit, 1.0), (neg_limit, -1.0)):
        lim = lim.clamp_min(1e-3)
        knee = 0.7 * lim
        span = lim - knee
        v = x * sign
        over = v > knee
        rolled = knee + span * torch.tanh((v - knee) / span)
        out = torch.where(over, rolled * sign, out)
    return out


def _sample_x(src, xs):
    """Sample src (B,C,H,W) at per-pixel x positions xs (B,1,H,W) keeping the row."""
    b, _, h, w = src.shape
    gx = xs.squeeze(1) * (2.0 / max(w - 1, 1)) - 1.0
    gy = torch.linspace(-1.0, 1.0, h, device=src.device).view(1, h, 1).expand(b, h, w)
    grid = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)


OCCLUSION_FILL = True     # Advanced: background-aware filling of revealed areas


def _hmax(x, r):
    return F.max_pool2d(x, kernel_size=(1, 2 * r + 1), stride=1, padding=(0, r)) if r > 0 else x


def _shift(x, s, positive):
    """Shift along width by s pixels: positive=True takes the value from the LEFT (x - s)."""
    if positive:
        return torch.cat([x[..., :1].expand(*x.shape[:-1], s) * 0, x[..., :-s]], dim=-1)
    return torch.cat([x[..., s:], x[..., -1:].expand(*x.shape[:-1], s) * 0], dim=-1)


def _fill_holes(val, hole, direction, max_gap):
    """Fill revealed (disoccluded) pixels with picture from the BACKGROUND side.
    For the left eye things move right, so the revealed strip is on the left of an object and
    the background is further left (and the mirror for the right eye)."""
    filled = (~hole).float()
    dpos = (direction > 0).float() if torch.is_tensor(direction) else torch.tensor(float(direction > 0),
                                                                                  device=val.device)
    s = 1
    while s <= max_gap and bool((filled < 0.5).any()):
        cl, ol = _shift(val, s, True), _shift(filled, s, True)       # from the left
        cr, orr = _shift(val, s, False), _shift(filled, s, False)    # from the right
        cand = cl * dpos + cr * (1 - dpos)
        ok = ol * dpos + orr * (1 - dpos)
        take = (1 - filled) * ok
        val = val * (1 - take) + cand * take
        filled = torch.clamp(filled + take, 0, 1)
        s *= 2
    return val


MIRROR_FILL = True        # revealed background gets mirrored background TEXTURE (no streaks)


def _mirror_fill(val, hole, direction, max_gap):
    """Revealed strips: instead of repeating the last background pixel across the gap (horizontal
    streaks), mirror the background next to the gap into it - pixel k inside the gap takes the
    background pixel k steps on the other side of the gap's edge - so its texture continues. A light
    blur inside the gap hides the seam. Gaps wider than max_gap keep the plain fill."""
    b, c, h, w = val.shape
    x = torch.arange(w, device=val.device, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)
    valid = ~hole
    neg = torch.full_like(x, -1.0)
    last_v = torch.cummax(torch.where(valid, x, neg), dim=-1)[0]                       # last valid on the left
    xr = (w - 1) - x
    next_v = (w - 1) - torch.flip(torch.cummax(torch.flip(torch.where(valid, xr, neg), [-1]), dim=-1)[0], [-1])
    has_l, has_r = last_v >= 0, next_v <= (w - 1)
    src_l = (2 * last_v - x).clamp(0, w - 1)          # mirror around the left edge of the gap
    src_r = (2 * next_v - x).clamp(0, w - 1)          # mirror around the right edge of the gap
    dpos = (direction > 0) if torch.is_tensor(direction) else torch.full_like(x, float(direction > 0)) > 0.5
    use_l = torch.where(dpos, has_l, ~has_r)          # background side first, the other side if none
    src = torch.where(use_l, src_l, src_r)
    dist = torch.where(use_l, x - last_v, next_v - x)
    ok = hole & (dist <= max_gap) & (has_l | has_r)
    srci = src.long()
    ok = ok & torch.gather(valid, -1, srci)            # the mirrored pixel must be real background
    mir = torch.gather(val, -1, srci.expand(b, c, h, w))
    okf = ok.float()
    out = val * (1 - okf) + mir * okf
    soft = F.avg_pool2d(out, 3, stride=1, padding=1, count_include_pad=False)
    hf = hole.float()
    return out * (1 - hf * 0.5) + soft * (hf * 0.5)


def warp_view(img, disp, direction, iterations=4, fill=None, info=None):
    """Backward-warp img horizontally. disp: (B,1,H,W) in pixels, positive = in front of
    the screen. direction=+1 for the left eye, -1 for the right eye (a number, or a (B,1,1,1)
    tensor to warp both eyes in one call).

    The search starts from the NEAREST disparity around each pixel, so a foreground object
    always wins over the background where both could be seen (objects keep their true width
    instead of shrinking on one side and leaving a ghost copy on the other). Pixels whose
    disparity doesn't agree with where they were taken from are revealed background: they are
    filled from the background side (occlusion fill) instead of stretching the foreground."""
    b, _, h, w = img.shape
    fill = OCCLUSION_FILL if fill is None else fill
    base = torch.arange(w, device=img.device, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)
    r = int(min(48, max(0.0, float(disp.abs().max()) / 2.0) + 1))
    d = _hmax(disp, r)
    for _ in range(iterations):
        xs = base - direction * 0.5 * d
        d = _sample_x(disp, xs)
    xs = base - direction * 0.5 * d
    out = _sample_x(img, xs)
    if info is not None:
        info["xs"] = xs
    if not fill:
        return out
    chk = _sample_x(disp, xs)
    hole = (chk - d).abs() > torch.clamp(0.1 * d.abs(), min=0.75)
    if info is not None:                 # 🎬 Studio 3D paints these from the clean plate
        info["hole"] = hole
    filled = _fill_holes(out, hole, direction, max_gap=2 * r + 2)
    if MIRROR_FILL:
        try:
            return _mirror_fill(filled, hole, direction, max_gap=2 * r + 2)
        except RuntimeError as e:      # noqa  never let the texture fill stop a conversion
            if "out of memory" in str(e).lower():
                raise
    return filled


def floating_window(view, width_px, side):
    """Black ramp on one side of a view so out-of-screen objects aren't cut by the frame edge."""
    b, _, h, w = view.shape
    x = torch.arange(w, device=view.device, dtype=torch.float32).view(1, 1, 1, w)
    wpx = width_px.view(b, 1, 1, 1)
    if side == "left":
        dist = x
    else:
        dist = (w - 1) - x
    ramp = ((dist - wpx * 0.6) / (wpx * 0.4 + 1e-3)).clamp(0, 1)
    ramp = torch.where(wpx < 1.0, torch.ones_like(ramp), ramp)
    return view * ramp


def paint_from_plate(out, info, plate_view, plate_info, pd, cd, stats=None):
    """🎬 Studio 3D painting: revealed strips (both eyes stacked, 2B) take the REAL background from the clean
    plate's own eye view where it was seen earlier in the shot and lies clearly behind what covers it now.
    pd / cd: plate depth and current depth (2B,1,H,W)."""
    hole = info.get("hole")
    if hole is None:
        return out
    behind = _sample_x(pd.float(), plate_info["xs"]) < _sample_x(cd.float(), info["xs"]) - 0.04
    ok = hole & behind
    okf = ok.float()
    res = out * (1 - okf) + plate_view * okf
    info["invented"] = hole & ~ok
    if stats is not None:
        b = out.shape[0] // 2
        h = hole.float().mean(dim=(1, 2, 3)).cpu().numpy()
        r = (hole & ~ok).float().mean(dim=(1, 2, 3)).cpu().numpy()
        stats["holes"] = (h[:b] + h[b:]) / 2
        stats["invented"] = (r[:b] + r[b:]) / 2
    return res


def render_stereo(img, norm_depth, params, edge=2, smooth=2, plate=None, stats=None, post=None):
    """img: (B,3,H,W) 0..1. norm_depth: (B,1,h,w) 0..1 (1=near).
    params: dict of (B,) tensors: budget_px, convergence, gamma, pop_px, bg_px, fw_left, fw_right.
    plate: optional 🎬 Studio 3D clean plate (see paint_from_plate); stats: dict that receives the
    per-frame share of revealed / invented picture; post(both (2B,3,H,W), info) -> both: 🎬 Studio 3D's AI
    painting + eye-view refinement (info: 'hole' revealed, 'invented' still missing after the plate, 'disp').
    Returns left, right (B,3,H,W)."""
    b, _, h, w = img.shape
    v = lambda k: params[k].view(b, 1, 1, 1)

    def to_disp(nd):
        d = nd.clamp(0, 1) ** v("gamma")
        d = refine_depth(d, dilate=int(edge), smooth=int(smooth))
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return soft_limit(v("budget_px") * (d - v("convergence")), v("pop_px"), v("bg_px"))
    disp = to_disp(norm_depth)
    # both eyes in ONE batched warp (half the GPU kernel launches)
    dirs = torch.cat([torch.ones(b, device=img.device), -torch.ones(b, device=img.device)]).view(2 * b, 1, 1, 1)
    global OCCLUSION_FILL
    info = {} if (plate is not None or stats is not None or post is not None) else None
    try:
        both = warp_view(torch.cat([img, img]), torch.cat([disp, disp]), dirs, info=info)
    except RuntimeError as e:          # never let the edge filler stop a conversion
        if not OCCLUSION_FILL or "out of memory" in str(e).lower():
            raise
        print(f"Occlusion fill disabled ({e}) - using the standard warp.")
        OCCLUSION_FILL = False
        info = None
        both = warp_view(torch.cat([img, img]), torch.cat([disp, disp]), dirs)
    if info is not None and "hole" in info:
        info["disp"] = torch.cat([disp, disp])
        if plate is not None:          # the clean plate seen by each eye (its own depth, no filling needed)
            pimg, pd, cd = plate
            pdisp = to_disp(pd)
            pinfo = {}
            pview = warp_view(torch.cat([pimg, pimg]).float(), torch.cat([pdisp, pdisp]), dirs, fill=False,
                              info=pinfo)
            both = paint_from_plate(both, info, pview, pinfo, torch.cat([pd, pd]), torch.cat([cd, cd]), stats)
        elif stats is not None:
            b = img.shape[0]
            h = info["hole"].float().mean(dim=(1, 2, 3)).cpu().numpy()
            stats["holes"] = stats["invented"] = (h[:b] + h[b:]) / 2
        if "invented" not in info:
            info["invented"] = info["hole"]
        if post is not None:
            both = post(both, info)
    left, right = both[:b], both[b:]
    left = floating_window(left, params["fw_left"], "left")
    right = floating_window(right, params["fw_right"], "right")
    return left, right


# ---------------------------------------------------------------- 🔮 multi-view (glasses-free 3D displays)
def render_views(img, norm_depth, params, n_views, spread=0.9, edge=2, smooth=2):
    """One frame -> n_views views from left-most to right-most camera (for glasses-free displays).
    img (1,3,H,W), norm_depth (1,1,h,w), params of (1,) tensors. Returns (n_views,3,H,W). The outer views are
    `spread` times the normal left / right eye positions; the depth uses the same parallax rules as the eyes."""
    _, _, h, w = img.shape
    v = lambda k: params[k].view(1, 1, 1, 1)
    d = norm_depth.clamp(0, 1) ** v("gamma")
    d = refine_depth(d, dilate=int(edge), smooth=int(smooth))
    d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
    disp = soft_limit(v("budget_px") * (d - v("convergence")), v("pop_px"), v("bg_px"))
    n = int(n_views)
    t = torch.linspace(1.0, -1.0, n, device=img.device).view(n, 1, 1, 1) * float(spread)   # +1 = left-most
    out = []
    for k0 in range(0, n, 12):                         # a dozen views at a time (memory)
        k1 = min(n, k0 + 12)
        m = k1 - k0
        out.append(warp_view(img.expand(m, -1, -1, -1).contiguous(), disp.expand(m, -1, -1, -1).contiguous(),
                             t[k0:k1]))
    return torch.cat(out)


def quilt(views, cols, rows):
    """(cols*rows,3,h,w) views -> one quilt picture (3, rows*h, cols*w): view 0 bottom-left, left -> right,
    bottom row first (the Looking Glass convention)."""
    n, c, h, w = views.shape
    q = torch.zeros((c, rows * h, cols * w), device=views.device, dtype=views.dtype)
    for k in range(min(n, cols * rows)):
        col, row = k % cols, k // cols
        y = (rows - 1 - row) * h
        q[:, y:y + h, col * w:(col + 1) * w] = views[k]
    return q


# ---------------------------------------------------------------- 🎞 cinematic focus (2D depth of field)
FOCUS_LEVELS = 4


def refocus(img, norm_depth, focus, strength=1.0, max_radius=None):
    """2D lens look from the depth: pixels at the focus depth stay sharp, the further in front of or behind it
    the softer they get (like a large-aperture cinema lens, as DaVinci Resolve's CineFocus does).
    img (B,3,H,W) 0..1; norm_depth (B,1,h,w) 0..1 (1 = near); focus (B,) depth of the subject (0..1)."""
    b, _, h, w = img.shape
    r = max(2, int(round(max_radius if max_radius else w * 0.006)))
    d = F.interpolate(norm_depth.float(), size=(h, w), mode="bilinear", align_corners=False)
    d = blur(d, 2)                                                    # soft transitions at depth edges
    coc = ((d - focus.view(b, 1, 1, 1)).abs() * 2.5 * float(strength)).clamp(0, 1) * (FOCUS_LEVELS - 1)
    levels = [img] + [blur(img, max(1, int(round(r * k / (FOCUS_LEVELS - 1))))) for k in range(1, FOCUS_LEVELS)]
    out = levels[0] * 0
    for k in range(FOCUS_LEVELS):
        wk = (1 - (coc - k).abs()).clamp(0, 1)                        # weight of blur level k (linear blend)
        out = out + levels[k] * wk
    return out.clamp(0, 1)


# ---------------------------------------------------------------- advanced depth filters
def _box(x, r):
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)


def guided_filter(depth, img, radius=4, eps=1e-3, amount=1.0):
    """Edge-aware depth: snaps depth edges to the picture's real object edges (He et al. guided
    filter, guide = luma of the frame at depth resolution). amount 0..1 blends with the original."""
    if amount <= 0:
        return depth
    g = F.interpolate(img, size=depth.shape[-2:], mode="area")
    g = (0.299 * g[:, 0:1] + 0.587 * g[:, 1:2] + 0.114 * g[:, 2:3])
    mi, mp = _box(g, radius), _box(depth, radius)
    cov = _box(g * depth, radius) - mi * mp
    var = _box(g * g, radius) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    out = _box(a, radius) * g + _box(b, radius)
    return (depth + (out - depth) * float(amount)).clamp(0, 1)


def detail_boost(depth, amount=0.5, radius=6):
    """Adds fine depth relief (faces, folds, textures) by boosting local depth contrast."""
    if amount <= 0:
        return depth
    return (depth + (depth - blur(depth, radius)) * float(amount) * 1.5).clamp(0, 1)
