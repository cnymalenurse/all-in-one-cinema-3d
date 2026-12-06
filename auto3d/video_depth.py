# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Video Depth Anything (Small, Apache-2.0) - a *temporal* depth model.

Normal depth models look at one frame at a time, so depth can "breathe" or flicker from frame
to frame. Video Depth Anything looks at a 32-frame window, which gives rock-steady 3D.

Runs through ONNX Runtime (CUDA on NVIDIA, DirectML on AMD/Intel, CPU otherwise) using the
ONNX export of the official checkpoint:
    encoder  [1,3,518,910]  -> 4 x [1,2405,384] ViT features   (once per frame)
    head     4 x [32,2405,384] -> [32,1,518,910] depth          (once per window)

Long-video strategy (after the paper): every window = 2 older key frames + recent context
frames + the new frames. New depth is scale/shift-aligned to the depth already produced for the
context frames, so depth stays consistent across the whole scene. At a scene cut the history is
cleared so one shot never leaks into the next."""
import os
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

REPO = "TheoreticallyTim/theoreticallypose-vda"
ENCODER_FILE = "vda_vits_encoder_518x910_fp16.onnx"
HEAD_FILE = "vda_vits_head_T32_37x65_fp16.onnx"
FILES = [ENCODER_FILE, HEAD_FILE]
IN_H, IN_W = 518, 910
WINDOW = 32          # frames the temporal head sees at once
KEYS = 2             # older key frames kept for long-range consistency
KEY_EVERY = 12       # a new key frame every N frames
MAX_NEW = 22         # new frames per window (leaves >= 8 context frames, as in the paper)
_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def download(log=print):
    """Return local paths of the two ONNX files (downloads ~60 MB on first use)."""
    from huggingface_hub import hf_hub_download
    out = []
    for f in FILES:
        try:
            out.append(hf_hub_download(REPO, f, local_files_only=True))
        except Exception:
            log(f"  downloading {f} ...")
            out.append(hf_hub_download(REPO, f))
    return out


def is_downloaded():
    try:
        from huggingface_hub import try_to_load_from_cache
        return all(isinstance(try_to_load_from_cache(REPO, f), str) for f in FILES)
    except Exception:
        return False


def _vendor(backend):
    return {"cuda": "nvidia", "directml": "amd", "rocm": "amd"}.get(backend, "cpu")


def _fit(h, w):
    """Aspect-preserving fit into the fixed 518x910 input -> (fh, fw, top, left)."""
    s = min(IN_H / h, IN_W / w)
    fh, fw = max(14, int(round(h * s))), max(14, int(round(w * s)))
    return fh, fw, (IN_H - fh) // 2, (IN_W - fw) // 2


def _align(new, ref):
    """Least-squares scale+shift mapping `new` onto `ref` (numpy, any shape)."""
    a, b = new.reshape(-1)[::37], ref.reshape(-1)[::37]
    am, bm = a.mean(), b.mean()
    var = ((a - am) ** 2).mean()
    if var < 1e-10:
        return 1.0, float(bm - am)
    s = float(((a - am) * (b - bm)).mean() / var)
    if not np.isfinite(s) or s <= 0.05:      # disagreement -> match the range instead
        s = float((b.std() + 1e-6) / (a.std() + 1e-6))
    return s, float(bm - s * am)


class VideoDepthEstimator:
    """Same interface as DepthEstimator, plus temporal memory.

    est(frames)               -> independent frames (analysis, preview) - history untouched
    est(frames, cuts=[...])   -> consecutive movie frames; history carried between calls"""
    temporal = True
    preferred_batch = MAX_NEW

    def __init__(self, model_name, device, backend="cuda", input_height=0, log=print):
        from .colorize import _new_session
        self.name, self.device, self.backend = model_name, device, backend
        self.input_height = IN_H
        log(f"Loading depth model {model_name} ({REPO}) - first use downloads it (~60 MB)...")
        enc_path, head_path = download(log)
        vendor = _vendor(backend)
        self.enc = _new_session(enc_path, vendor, lambda m: None)
        self.head = _new_session(head_path, vendor, lambda m: None)
        self.enc_in = self.enc.get_inputs()[0].name
        self.head_in = [i.name for i in self.head.get_inputs()]
        if len(self.head_in) != 4:
            raise RuntimeError(f"unexpected head inputs {self.head_in}")
        used = self.enc.get_providers()[0].replace("ExecutionProvider", "")
        self.reset()
        self._selftest()
        log(f"  ready on {used} (temporal 32-frame window, input {IN_H}x{IN_W}).")

    # ------------------------------------------------------------ state
    def reset(self):
        """Forget the previous shot (call at scene cuts and new segments)."""
        self.hist = deque(maxlen=WINDOW)    # (features, depth at model res) of recent frames
        self.keys = deque(maxlen=KEYS)      # older key frames
        self.count = 0

    def _selftest(self):
        x = torch.rand(1, 3, 90, 160, device=self.device)
        d = self(x)
        if d.shape[0] != 1 or not torch.isfinite(d).all():
            raise RuntimeError("Video Depth Anything self-test failed")

    def model_size(self, h, w):
        fh, fw, _, _ = _fit(h, w)
        return fh, fw

    # ------------------------------------------------------------ ONNX parts
    def _prep(self, frames):
        """(B,3,H,W) 0..1 tensor -> list of (1,3,518,910) float32 numpy, letterboxed."""
        _, _, h, w = frames.shape
        fh, fw, top, left = _fit(h, w)
        x = F.interpolate(frames.float(), size=(fh, fw), mode="bilinear", align_corners=False)
        x = x.clamp(0, 1).cpu().numpy()
        x = (x - _MEAN) / _STD
        canvas = np.zeros((x.shape[0], 3, IN_H, IN_W), np.float32)
        canvas[:, :, top:top + fh, left:left + fw] = x
        return [canvas[i:i + 1] for i in range(canvas.shape[0])], (fh, fw, top, left)

    def _encode(self, img):
        outs = self.enc.run(None, {self.enc_in: img})
        return [np.asarray(o, np.float32).reshape(-1, o.shape[-1]) for o in outs[:4]]

    def _run_head(self, feats):
        """feats: list (len WINDOW) of per-frame [4 x (2405,384)] -> (WINDOW, 518, 910)."""
        feed = {name: np.stack([f[k] for f in feats]).astype(np.float32)
                for k, name in enumerate(self.head_in)}
        d = self.head.run(None, feed)[0]
        return np.asarray(d, np.float32).reshape(WINDOW, IN_H, IN_W)

    # ------------------------------------------------------------ window logic
    def _window(self, new_feats):
        """Depth for consecutive new frames using the carried history."""
        ctx = list(self.keys) + list(self.hist)
        ctx = ctx[-(WINDOW - len(new_feats)):] if len(new_feats) < WINDOW else []
        seq = [c[0] for c in ctx] + new_feats
        pad = WINDOW - len(seq)
        seq = [seq[0]] * pad + seq                 # start of a shot: repeat the first frame
        d = self._run_head(seq)[pad:]
        n_ctx = len(ctx)
        new = d[n_ctx:]
        if n_ctx:
            prev = np.stack([c[1] for c in ctx])
            s, t = _align(d[:n_ctx], prev)
            new = new * s + t
        return np.maximum(new, 0)

    def _sequence(self, feats):
        out = []
        for i in range(0, len(feats), MAX_NEW):
            chunk = feats[i:i + MAX_NEW]
            depth = self._window(chunk)
            for f, dd in zip(chunk, depth):
                if self.count and self.count % KEY_EVERY == 0 and len(self.hist) == WINDOW:
                    self.keys.append(self.hist[0])          # oldest context becomes a key frame
                self.hist.append((f, dd))
                self.count += 1
            out.extend(depth)
        return out

    @torch.inference_mode()
    def __call__(self, frames, cuts=None):
        imgs, (fh, fw, top, left) = self._prep(frames)
        feats = [self._encode(im) for im in imgs]
        if cuts is None:     # independent stills: no shared history
            saved = (self.hist, self.keys, self.count)
            res = []
            for f in feats:
                self.reset()
                res.extend(self._sequence([f]))
            self.hist, self.keys, self.count = saved
        else:
            res, run = [], []
            for f, cut in zip(feats, cuts):
                if cut and run:
                    res.extend(self._sequence(run))
                    run = []
                if cut:
                    self.reset()
                run.append(f)
            if run:
                res.extend(self._sequence(run))
        d = np.stack(res)[:, top:top + fh, left:left + fw]
        return torch.from_numpy(np.ascontiguousarray(d)).unsqueeze(1).to(self.device)


def available():
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


if __name__ == "__main__":   # quick manual test:  python -m auto3d.video_depth
    os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(__file__)), "models"))
    est = VideoDepthEstimator("Video Depth Anything Small", "cpu", backend="cpu")
    print(est(torch.rand(3, 3, 270, 480), cuts=[True, False, False]).shape)
