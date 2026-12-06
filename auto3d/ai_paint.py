# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🖌 AI painting of revealed areas (🎬 Studio 3D, stage 3).

When an eye view is made, strips beside objects become visible that the original camera never saw. Studio 3D
first takes the REAL background from earlier frames of the shot (clean plate). What is still missing is painted
here by an inpainting AI - LaMa ("big-lama", Samsung AI, Apache-2.0; ONNX port Carve/LaMa-ONNX, 512 x 512) - which
continues the surrounding textures and structures instead of mirroring them.

Speed: only strips at least MIN_WIDTH pixels wide are painted (thinner ones look right with the mirror fill),
nearby strips are painted together in one 512 x 512 piece around them, at most MAX_TILES pieces per eye view,
and only the piece (never the whole frame) travels between the graphics card and the AI.
Optional: installed by download_models.bat / the installer; without it the mirror fill is used."""
import numpy as np

REPO = "Carve/LaMa-ONNX"
FILE = "lama_fp32.onnx"
TILE = 512
MIN_WIDTH = 5           # px (at work size): thinner strips keep the mirror fill
MAX_TILES = 3           # pieces per eye view
CONTEXT = 48            # px of picture around the strips that the AI sees


def is_installed():
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(REPO, FILE), str)
    except Exception:       # noqa
        return False


def download(log=print, stop=None):
    from huggingface_hub import hf_hub_download
    log("  🖌 AI painting model (LaMa, ~200 MB) ...")
    return hf_hub_download(REPO, FILE)


class Painter:
    def __init__(self, backend="cuda", log=print):
        from huggingface_hub import hf_hub_download
        from .colorize import _new_session
        from .video_depth import _vendor
        p = hf_hub_download(REPO, FILE, local_files_only=True)
        self.sess = _new_session(p, _vendor(backend), lambda m: None)
        ins = self.sess.get_inputs()
        self.img_in = next(i.name for i in ins if (i.shape[1] if len(i.shape) > 1 else 3) == 3)
        self.mask_in = next(i.name for i in ins if i.name != self.img_in)
        self.out = self.sess.get_outputs()[0].name
        self.scale = self._range()
        self.tiles = 0
        log(f"  🖌 AI painting ready on {self.sess.get_providers()[0].replace('ExecutionProvider', '')}")

    def _range(self):
        """Some exports give 0..255, some 0..1 - measured once on a grey picture."""
        img = np.full((1, 3, TILE, TILE), 0.5, np.float32)
        m = np.zeros((1, 1, TILE, TILE), np.float32)
        m[..., 200:300, 200:300] = 1
        y = self.run(img, m, raw=True)
        return 1.0 / 255.0 if float(np.nanmax(y)) > 2.0 else 1.0

    def run(self, img, mask, raw=False):
        y = self.sess.run([self.out], {self.img_in: img.astype(np.float32), self.mask_in: mask.astype(np.float32)})[0]
        return y if raw else np.clip(y * self.scale, 0, 1)

    def paint(self, views, mask):
        """views (N,3,H,W) torch 0..1, mask (N,1,H,W) bool torch (still-invented pixels) -> views painted."""
        import cv2
        import torch
        import torch.nn.functional as F
        N, _, H, W = views.shape
        sc = 1.0 if H <= 720 else 720.0 / H                   # strips are found at <= 720 lines (fast)
        hs, ws = max(8, int(round(H * sc))), max(8, int(round(W * sc)))
        small = F.interpolate(mask.float(), size=(hs, ws), mode="area").cpu().numpy()[:, 0] > 0.25
        out = views
        k = np.ones((1, MIN_WIDTH), np.uint8)
        for i in range(N):
            m = small[i]
            if m.sum() < MIN_WIDTH * 8:
                continue
            wide = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k) > 0   # only strips >= MIN_WIDTH
            if wide.sum() < MIN_WIDTH * 8:
                continue
            grp = cv2.dilate(wide.astype(np.uint8), np.ones((1, 61), np.uint8))   # neighbouring strips together
            n, _, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
            order = np.argsort(-st[1:, cv2.CC_STAT_AREA])[:MAX_TILES] + 1
            for c in order:
                x, y, w, h = (int(v) for v in st[c, :4])
                side = max(w, h) + 2 * CONTEXT
                cx, cy = x + w // 2, y + h // 2
                side_f = int(round(min(max(side / sc, TILE * 0.5), H, W)))   # full-resolution square
                X0 = int(np.clip(cx / sc - side_f // 2, 0, W - side_f))
                Y0 = int(np.clip(cy / sc - side_f // 2, 0, H - side_f))
                crop = out[i:i + 1, :, Y0:Y0 + side_f, X0:X0 + side_f].float()
                mcrop = mask[i:i + 1, :, Y0:Y0 + side_f, X0:X0 + side_f].float()
                ci = F.interpolate(crop, size=(TILE, TILE), mode="area" if side_f > TILE else "bilinear")
                mi = (F.interpolate(mcrop, size=(TILE, TILE), mode="area") > 0.01).float()
                mi_np = cv2.dilate(mi.cpu().numpy()[0, 0], np.ones((5, 5), np.uint8))[None, None]
                res = self.run(ci.cpu().numpy(), mi_np)
                res = torch.from_numpy(res.astype(np.float32)).to(crop.device)
                res = F.interpolate(res, size=(side_f, side_f), mode="bilinear", align_corners=False)
                a = mcrop                                                    # only the missing pixels change
                patch = crop * (1 - a) + res * a
                if out is views:
                    out = views.clone()
                out[i:i + 1, :, Y0:Y0 + side_f, X0:X0 + side_f] = patch.to(out.dtype)
                self.tiles += 1
        return out


_P = {}


def get(backend="cuda", log=print):
    """The shared painter, or None when the model isn't installed / can't start."""
    if "p" in _P:
        return _P["p"]
    p = None
    if is_installed():
        try:
            p = Painter(backend, log)
        except Exception as e:      # noqa
            log(f"  🖌 AI painting not used ({type(e).__name__}: {str(e)[:80]})")
    else:
        log("  🖌 AI painting not installed - run download_models.bat for it (the mirror fill is used)")
    _P["p"] = p
    return p
