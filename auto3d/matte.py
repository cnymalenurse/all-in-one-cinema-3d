# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🪶 Soft edges - matting for hair, fur, smoke, glass and motion blur (🎬 Studio 3D, stage 2).

Depth maps have hard borders: a strand of hair is either "person" or "wall". In 3D that tears soft edges - hair
gets a cut-out outline with a halo of background stuck to it. Studios pull a MATTE there: how much of every edge
pixel belongs to the thing in front (alpha 0..1). Here the rotoscoping gives the matte AI a trimap (surely in front
/ surely behind / unsure band along the depth border) and ViTMatte (hustvl/vitmatte-small-composition-1k,
Apache-2.0, built into transformers) works out the alpha in the unsure band. The depth there then blends between
the near and the far side by that alpha, so hair and smoke spread softly between the two depths instead of
tearing. Optional: installed by download_models.bat; skipped if absent.

Speed: one pass per frame at MATTE_W pixels wide, only on frames that have people or a clear main subject."""
import numpy as np

REPO = "hustvl/vitmatte-small-composition-1k"
MATTE_W = 768          # matting width (enough for hair, fast)
BAND = 0.012           # unsure band half-width, share of the frame width
EDGE = 0.04            # depth jump that makes a border


def is_installed():
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(REPO, "config.json"), str)
    except Exception:       # noqa
        return False


def download(log=print, stop=None):
    from huggingface_hub import snapshot_download
    log("  🪶 soft-edge matting model (ViTMatte small, ~100 MB) ...")
    return snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors"])


def trimap(d, band_px):
    """d (h,w) depth 0..1 (1 = near) -> trimap uint8 (0 behind, 128 unsure, 255 in front) or None if no borders.
    In front = the near side of a depth border; the unsure band is band_px wide on both sides."""
    import cv2
    j = np.zeros_like(d)
    j[:, 1:-1] = np.abs(d[:, 2:] - d[:, :-2])
    j[1:-1, :] = np.maximum(j[1:-1, :], np.abs(d[2:, :] - d[:-2, :]))
    edge = j > EDGE
    if edge.sum() < 20:
        return None
    r = max(2, int(band_px))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    unsure = cv2.dilate(edge.astype(np.uint8), k) > 0
    hi = cv2.dilate(d, k)
    lo = cv2.erode(d, k)
    mid = (hi + lo) / 2
    # every pixel is compared with the middle depth of its NEAREST border (in front of it or behind it)
    _, lab = cv2.distanceTransformWithLabels((~edge).astype(np.uint8), cv2.DIST_L2, 3,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    src = np.zeros(int(lab.max()) + 1, np.float32)
    src[lab[edge]] = mid[edge]
    near = d > src[lab]
    tri = np.where(near, 255, 0).astype(np.uint8)
    tri[unsure] = 128
    return tri


class Matter:
    def __init__(self, device="cuda", log=print):
        import torch
        from transformers import VitMatteForImageMatting
        self.torch = torch
        self.device = device
        self.half = str(device).startswith("cuda")
        m = VitMatteForImageMatting.from_pretrained(REPO)
        m.eval()
        self.model = (m.half() if self.half else m).to(device)
        self.frames = 0
        log("  🪶 soft-edge matting ready (hair, smoke, glass)")

    def alpha(self, img, tri):
        """img (3,H,W) torch 0..1 at matting size, tri (H,W) uint8 -> alpha (H,W) numpy 0..1."""
        torch = self.torch
        H, W = tri.shape
        x = (img.float() - 0.5) / 0.5
        t = torch.from_numpy(tri.astype(np.float32) / 255.0).to(x.device)[None]
        px = torch.cat([x, t], 0)[None]
        ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32           # the model wants multiples of 32
        if ph or pw:
            px = torch.nn.functional.pad(px, (0, pw, 0, ph), mode="replicate")
        with torch.inference_mode():
            a = self.model(pixel_values=px.half() if self.half else px).alphas
        self.frames += 1
        return a[0, 0, :H, :W].float().clamp(0, 1).cpu().numpy()

    def soften(self, norm, frame):
        """norm (1,h,w) torch depth, frame (3,H,W) torch 0..1 -> depth with soft edges (same shape)."""
        import cv2
        torch = self.torch
        F = torch.nn.functional
        _, h, w = norm.shape
        mw = min(MATTE_W, frame.shape[-1])
        mh = max(32, int(round(frame.shape[-2] * mw / frame.shape[-1])))
        dm = F.interpolate(norm[None].float(), size=(mh, mw), mode="bilinear", align_corners=False)[0, 0]
        d = dm.cpu().numpy().astype(np.float32)
        tri = trimap(d, BAND * mw)
        if tri is None:
            return norm
        img = F.interpolate(frame[None].float(), size=(mh, mw), mode="area")[0]
        a = self.alpha(img, tri)
        r = max(2, int(BAND * mw) + 1)
        k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        fg, bg = cv2.dilate(d, k), cv2.erode(d, k)
        soft = np.where(tri == 128, a * fg + (1 - a) * bg, d).astype(np.float32)
        delta = torch.from_numpy(soft - d).to(norm.device)[None, None]
        delta = F.interpolate(delta, size=(h, w), mode="bilinear", align_corners=False)[0]
        return (norm + delta).clamp(0, 1)


_M = {}


def get(device="cuda", log=print):
    if "m" in _M:
        return _M["m"]
    m = None
    if is_installed():
        try:
            m = Matter(device, log)
        except Exception as e:      # noqa
            log(f"  🪶 soft-edge matting not used ({type(e).__name__}: {str(e)[:80]})")
    else:
        log("  🪶 soft-edge matting not installed - run download_models.bat for softer hair / smoke edges")
    _M["m"] = m
    return m
