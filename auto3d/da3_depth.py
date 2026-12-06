# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Depth Anything 3 Mono Large (ByteDance, 2025, Apache-2.0) through ONNX Runtime.

The monocular member of the Depth Anything 3 family, ONNX build made for stereo / disparity work
(Jens-Duttke/Depth-Anything-3-MONO-ONNX, Apache-2.0, fp16):
    input   (1,3,S,S) float16, ImageNet-normalised RGB, S = 1036 | 728 | 518 | 364 | 252
    output  (1,1,S,S) float16 disparity 0..5 (higher = nearer, sky = 0; the model's own sky head is built in)
One frame per call (batch 1). The frame is resized to S x S and the result back to the frame's shape.
Dynamic height/width are left symbolic (pinning them breaks some ONNX Runtime versions)."""
import numpy as np
import torch
import torch.nn.functional as F

REPO = "Jens-Duttke/Depth-Anything-3-MONO-ONNX"
FILE = "da-v3-mono-large_fp16_opset21_optimized.onnx"
SIZES = (1036, 728, 518, 364, 252)
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def size_for(input_height):
    """The supported square size closest to the wanted depth detail (518 default)."""
    want = int(input_height or 518)
    return min(SIZES, key=lambda s: abs(s - want))


def path(log=print, download=True):
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(REPO, FILE, local_files_only=True)
    except Exception:
        if not download:
            raise
        log(f"  downloading {FILE} (~660 MB, once) ...")
        return hf_hub_download(REPO, FILE)


class DA3Estimator:
    """Same interface as depth.DepthEstimator: est(frames (B,3,H,W) 0..1) -> (B,1,h,w) inverse depth."""
    temporal = False

    def __init__(self, model_name, device, backend="cuda", input_height=0, log=print):
        from .colorize import _new_session
        from .video_depth import _vendor
        self.name, self.device, self.backend = model_name, device, backend
        self.size = size_for(input_height)
        self.input_height = self.size
        log(f"Loading depth model {model_name} ({REPO}) ...")
        self.sess = _new_session(path(log), _vendor(backend), lambda m: None)
        self.inp = self.sess.get_inputs()[0].name
        self.out = self.sess.get_outputs()[0].name
        self._check()
        log(f"  ready on {self.sess.get_providers()[0].replace('ExecutionProvider', '')} "
            f"(input {self.size}x{self.size})")

    def _check(self):
        x = np.zeros((1, 3, self.size, self.size), np.float16)
        y = self.sess.run([self.out], {self.inp: x})[0]
        if y.shape[-1] != self.size:
            raise RuntimeError(f"unexpected output shape {y.shape}")

    def model_size(self, h, w):
        return self.size, max(14, int(round(self.size * w / max(h, 1))))

    def __call__(self, frames, cuts=None):
        b, _, h, w = frames.shape
        x = F.interpolate(frames.float(), size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = ((x - _MEAN.to(x.device)) / _STD.to(x.device)).cpu().numpy().astype(np.float16)
        outs = []
        for i in range(b):                                    # the export takes one frame at a time
            y = self.sess.run([self.out], {self.inp: x[i:i + 1]})[0].astype(np.float32)
            outs.append(np.nan_to_num(y, nan=0.0, posinf=5.0, neginf=0.0).clip(0, 1000))
        d = torch.from_numpy(np.concatenate(outs)).to(frames.device if hasattr(frames, "device") else "cpu")
        oh = self.size
        ow = max(14, int(round(self.size * w / max(h, 1))))   # back to the frame's shape (depth-map scale)
        return F.interpolate(d, size=(oh, ow), mode="bilinear", align_corners=False)
