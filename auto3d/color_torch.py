# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""An extra free colour AI that runs directly in PyTorch (no ONNX file exists for it).

DDColor-L (ModelScope)  - the large, photo-realistic DDColor (Apache-2.0). Network code is included in
                          auto3d/thirdparty/ddcolor; the 912 MB weights are installed by download_models.
(ColorMNet was removed.)"""
import os

from .config import FOLDERS

COLOR_DIR = os.path.join(FOLDERS["models"], "colorize")

DDCOLOR_L = dict(repo="piddnad/DDColor-models", file="ddcolor_modelscope.pth", size_gb=0.91)
DDCOLOR_TINY = dict(repo="piddnad/DDColor-models", file="ddcolor_paper_tiny.pth", size_gb=0.22)


def build(encoder="convnext-l"):
    """The DDColor network (thirdparty/ddcolor): convnext-l = DDColor-L / Artistic, convnext-t = DDColor Tiny."""
    from .thirdparty.ddcolor.model import DDColor
    return DDColor(encoder_name=encoder, decoder_name="MultiScaleColorDecoder",
                   input_size=[512, 512], num_output_channels=2, last_norm="Spectral",
                   do_normalize=False, num_queries=100, num_scales=3, dec_layers=9)


def load_weights(net, path, what="DDColor"):
    import torch
    ck = torch.load(path, map_location="cpu")
    sd = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
    sd = {k: (v.float() if hasattr(v, "is_floating_point") and v.is_floating_point() else v) for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if len(missing) > 10:
        raise RuntimeError(f"{what} weights do not fit ({len(missing)} missing)")
    return net


def _download(url, dest, log, what):
    from .hfget import fetch_url        # resumable, with progress and timeouts (never hangs silently)
    return fetch_url(url, dest, log, what)


# ============================================================== DDColor-L
class DDColorL:
    """DDColor large (photo-realistic). predict(gray (B,3,512,512) 0..1) -> ab (B,2,512,512)."""
    size = 512
    encoder, what, per_call = "convnext-l", "DDColor-L", 2

    def __init__(self, path, device, log=print):
        self.device = device
        net = load_weights(build(self.encoder), path, self.what)
        # Weights stay in full precision; the graphics card works in half precision through autocast.
        # (Converting the whole net with .half() broke it: its position encoding is always made in float32,
        # so layers got float32 input with half weights - "expected mat1 and mat2 to have the same dtype".)
        self.half = str(device).startswith("cuda")
        self.log = log
        self.net = net.float().to(device).eval()
        log(f"  {self.what} ready on {device}{' (mixed precision)' if self.half else ''}")

    def _run(self, x):
        import torch
        out = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            for i in range(0, x.shape[0], self.per_call):    # a few frames per call keeps memory low
                out.append(self.net(x[i:i + self.per_call]).float())
        return torch.cat(out, 0)

    def predict(self, gray):
        x = gray.to(self.device).float()
        try:
            return self._run(x)
        except RuntimeError as e:
            if not self.half or "dtype" not in str(e).lower():
                raise
            self.log(f"  {self.what}: mixed precision not possible here - using full precision")
            self.half = False                           # slower, but always works
            return self._run(x)


class DDColorTinyTuned(DDColorL):
    """🌙 DDColor Tiny fine-tuned on your approved films (finetune.py) - used in place of DDColor Tiny."""
    encoder, what, per_call = "convnext-t", "DDColor Tiny (fine-tuned on your films)", 4

