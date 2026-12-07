# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Face restoration (GFPGAN v1.4, Apache-2.0) - sharper, more natural faces in old or soft video.

Faces are found with OpenCV's YuNet detector (MIT/Apache, tiny), each face is aligned to the
standard 512x512 face template from its 5 landmarks (eyes, nose, mouth corners), restored by
GFPGAN (ONNX Runtime on the GPU), and blended back with a soft feathered mask. 'Strength' mixes
the restored face with the original so it never looks pasted on; very small faces (< 40 px)
are left alone because there is too little to work from."""
import os
import urllib.request

import numpy as np

from .config import FOLDERS

FACE_DIR = os.path.join(FOLDERS["models"], "faces")
GFPGAN_REPO = "netrunner-exe/Face-Upscalers-onnx"
GFPGAN_FILES = ["GFPGANv1.4.fp16.onnx", "GFPGANv1.4.onnx"]
YUNET = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET,
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET,
]
# FFHQ 512 template: left eye, right eye, nose, left mouth, right mouth
TEMPLATE = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)
MIN_FACE = 40


def _yunet_path(log=print):
    os.makedirs(FACE_DIR, exist_ok=True)
    p = os.path.join(FACE_DIR, YUNET)
    if os.path.exists(p) and os.path.getsize(p) > 100_000:
        return p
    for url in YUNET_URLS:
        try:
            log("Downloading face detector (YuNet, 0.2 MB)...")
            req = urllib.request.Request(url, headers={"User-Agent": "AllInOneCinema3DDeluxe"})
            data = urllib.request.urlopen(req, timeout=60).read()
            if len(data) > 100_000:
                with open(p, "wb") as f:
                    f.write(data)
                return p
        except Exception:
            continue
    raise RuntimeError("face detector could not be downloaded")


def _gfpgan_path(log=print):
    from huggingface_hub import hf_hub_download
    for f in GFPGAN_FILES:
        try:
            return hf_hub_download(GFPGAN_REPO, f, local_files_only=True)
        except Exception:
            pass
    log("Downloading GFPGAN v1.4 face model (~170 MB, first use only)...")
    err = None
    for f in GFPGAN_FILES:
        try:
            return hf_hub_download(GFPGAN_REPO, f)
        except Exception as e:      # noqa
            err = e
    raise RuntimeError(f"GFPGAN could not be downloaded ({err})")


def _full_precision(path, log=print):
    """GFPGAN's half-precision file gives flat, washed-out faces on NVIDIA CUDA (fp16 overflow inside the
    StyleGAN decoder), so faces came out darker and blurrier than the frame around them. A full-precision
    copy is made once from the file already on disk (no download, ~330 MB) and used instead."""
    if not path.endswith(".fp16.onnx"):
        return path
    out = os.path.join(FACE_DIR, os.path.basename(path).replace(".fp16.onnx", ".fp32.onnx"))
    if os.path.exists(out) and os.path.getsize(out) > 100_000_000:
        return out
    try:
        import onnx
        from onnx import TensorProto, numpy_helper
        log("Preparing the face AI in full precision (one time, a few seconds)...")
        m = onnx.load(path)
        half, full = TensorProto.FLOAT16, TensorProto.FLOAT

        def widen(t):
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))

        for t in m.graph.initializer:
            if t.data_type == half:
                widen(t)
        for n in m.graph.node:
            for a in n.attribute:
                if a.name == "to" and a.i == half:
                    a.i = full
                if a.HasField("t") and a.t.data_type == half:
                    widen(a.t)
        for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
            if v.type.tensor_type.elem_type == half:
                v.type.tensor_type.elem_type = full
        os.makedirs(FACE_DIR, exist_ok=True)
        onnx.save(m, out + ".part")
        os.replace(out + ".part", out)
        return out
    except Exception as e:      # noqa
        log(f"Full-precision face AI not possible ({type(e).__name__}) - using the half-precision file.")
        return path


def download_all(log=print):
    _yunet_path(log)
    _gfpgan_path(log)


def is_downloaded():
    try:
        from huggingface_hub import try_to_load_from_cache
        ok_g = any(isinstance(try_to_load_from_cache(GFPGAN_REPO, f), str) for f in GFPGAN_FILES)
        return ok_g and os.path.exists(os.path.join(FACE_DIR, YUNET))
    except Exception:
        return False


def similarity(src, dst):
    """Least-squares similarity transform (rotation + uniform scale + shift), 2x3, src -> dst."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / (s0 ** 2).sum(1).mean()
    t = mu_d - scale * R @ mu_s
    return np.hstack([scale * R, t[:, None]]).astype(np.float32)


_MASK = None


def _mask():
    """Feathered 512x512 blending mask (1 in the face, smooth fall-off to 0 at the edges)."""
    global _MASK
    if _MASK is None:
        import cv2
        m = np.zeros((512, 512), np.float32)
        cv2.ellipse(m, (256, 290), (200, 235), 0, 0, 360, 1.0, -1)
        _MASK = cv2.GaussianBlur(m, (0, 0), 22)[..., None]
    return _MASK


def match_tone(crop, fixed, sigma=10.0):
    """GFPGAN can make a face darker, lighter or flatter. Keep the original face's brightness, shading and
    contrast (local mean and spread) and take only the fine detail (eyes, skin texture) from the restored face."""
    import cv2
    w = np.array([0.299, 0.587, 0.114], np.float32)
    fixed = fixed.astype(np.float32)
    ly = crop.astype(np.float32) @ w
    lf = fixed @ w
    g = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)
    my, mf = g(ly), g(lf)
    sy = np.sqrt(np.maximum(g((ly - my) ** 2), 0)) + 1.0
    sf = np.sqrt(np.maximum(g((lf - mf) ** 2), 0)) + 1.0
    k = np.clip(sy / sf, 0.8, 1.6)
    target = my + (lf - mf) * k
    return fixed + (target - lf)[..., None]


def keep_gray(crop, fixed, limit=4.0):
    """Black-and-white film: GFPGAN invents skin colour (a pink box around the face). For a grey face crop
    only the restored brightness detail is used and the original grey colour is kept."""
    c = crop.astype(np.float32)
    chroma = np.abs(c - c.mean(axis=2, keepdims=True)).mean()
    if chroma > limit:
        return fixed
    y = fixed[..., 0] * 0.299 + fixed[..., 1] * 0.587 + fixed[..., 2] * 0.114
    return c - (c @ np.array([0.299, 0.587, 0.114], np.float32))[..., None] + y[..., None]


class FaceRestorer:
    def __init__(self, vendor, log=print):
        import cv2
        from .colorize import _new_session
        self.cv2 = cv2
        self.det = cv2.FaceDetectorYN.create(_yunet_path(log), "", (320, 320), 0.8, 0.3, 50)
        self.sess = _new_session(_full_precision(_gfpgan_path(log), log), vendor, lambda m: None)
        inp = self.sess.get_inputs()[0]
        self.inp, self.dtype = inp.name, (np.float16 if "float16" in inp.type else np.float32)
        self.faces_done = 0
        log(f"Face restoration ready (GFPGAN v1.4 on {self.sess.get_providers()[0].replace('ExecutionProvider', '')})")

    def detect(self, rgb):
        """-> list of (5,2) landmark arrays in full-frame pixels."""
        cv2 = self.cv2
        h, w = rgb.shape[:2]
        sc = min(1.0, 960.0 / max(w, h))
        small = cv2.resize(rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else rgb
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(np.ascontiguousarray(small[..., ::-1]))      # YuNet wants BGR
        out = []
        if faces is not None:
            for f in faces:
                if f[2] / sc < MIN_FACE or f[3] / sc < MIN_FACE:
                    continue
                out.append(f[4:14].reshape(5, 2) / sc)
        return out

    def restore_crop(self, crop):
        x = (crop.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None].astype(self.dtype)
        y = np.asarray(self.sess.run(None, {self.inp: x})[0], np.float32)[0]
        return ((np.clip(y, -1, 1) + 1) * 127.5).transpose(1, 2, 0)

    def __call__(self, rgb, strength=0.6):
        """rgb: uint8 HxWx3 frame -> same frame with restored faces."""
        cv2 = self.cv2
        if strength <= 0:
            return rgb
        lms = self.detect(rgb)
        if not lms:
            return rgb
        h, w = rgb.shape[:2]
        img = rgb.astype(np.float32)
        for lm in lms:
            M = similarity(lm, TEMPLATE)
            crop = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fixed = keep_gray(crop, match_tone(crop, self.restore_crop(crop)))
            fixed = crop * (1 - strength) + fixed * strength
            Mi = cv2.invertAffineTransform(M)
            back = cv2.warpAffine(fixed, Mi, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            m = cv2.warpAffine(_mask(), Mi, (w, h), flags=cv2.INTER_LINEAR)[..., None]
            img = img * (1 - m) + back * m
            self.faces_done += 1
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)
