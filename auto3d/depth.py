# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Monocular depth estimation with free HuggingFace models, plus blending of up to 3 models.

Every estimator returns *relative inverse depth* (bigger = nearer) so that all models,
including metric ones (ZoeDepth, Depth Pro), can be mixed together."""
import torch
import torch.nn.functional as F

from .config import MODEL_INFO

_IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
_HALF = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


def _norm_stats(repo, info):
    """Mean/std the model was trained with (read from its processor config)."""
    if info.get("norm") == "none":
        return [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    try:
        from transformers import AutoImageProcessor
        proc = AutoImageProcessor.from_pretrained(repo)
        mean, std = getattr(proc, "image_mean", None), getattr(proc, "image_std", None)
        if mean and std:
            return list(mean), list(std)
    except Exception:
        pass
    return _IMAGENET if info.get("multiple") == 14 else _HALF


class DepthEstimator:
    """One depth model. __call__(frames 0..1 (B,3,H,W)) -> (B,1,h,w) inverse depth."""

    def __init__(self, model_name, device, fp16=True, input_height=0, backend="cuda", log=print):
        from transformers import AutoModelForDepthEstimation
        if model_name in MODEL_INFO:
            info = MODEL_INFO[model_name]
        else:  # raw repo id
            info = dict(repo=model_name, kind="inverse", multiple=14, height=518)
        self.name, self.info = model_name, info
        self.device, self.backend = device, backend
        self.kind = info.get("kind", "inverse")
        self.multiple = max(1, info.get("multiple", 14))
        self.fixed = info.get("fixed")
        h = input_height or info.get("height", 518)
        # keep the user's "depth detail" choice but respect the model's native scale
        if input_height and info.get("height") and not self.fixed:
            h = int(round(input_height * info["height"] / 518))
        self.input_height = max(self.multiple, int(round(h / self.multiple)) * self.multiple)
        log(f"Loading depth model {model_name} ({info['repo']}) - first use downloads it...")
        mean, std = _norm_stats(info["repo"], info)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(std).view(1, 3, 1, 1).to(device)
        self.resize_mode = "bicubic" if backend in ("cuda", "rocm", "cpu") else "bilinear"
        try:   # PyTorch fused attention (SDPA) is faster where the model supports it
            model = AutoModelForDepthEstimation.from_pretrained(info["repo"], attn_implementation="sdpa")
        except Exception:
            model = AutoModelForDepthEstimation.from_pretrained(info["repo"])
        model = model.eval().to(device)
        self.half = False
        self.model = model
        if fp16 and backend != "cpu":
            try:
                self.model = model.half()
                self.half = True
                self._selftest()
            except Exception as e:
                log(f"  fp16 not supported for this model here ({type(e).__name__}); using fp32.")
                self.model = model.float()
                self.half = False
        if backend == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        log(f"  ready on {backend.upper()} ({'fp16' if self.half else 'fp32'}, input {self.input_height}px).")

    def _selftest(self):
        out = self(torch.rand(1, 3, 120, 216, device=self.device))
        if not torch.isfinite(out.float().cpu()).all():
            raise RuntimeError("non-finite output")

    def model_size(self, h, w):
        """Working resolution of this model's depth output for an h x w frame."""
        mh = self.input_height if not self.fixed else 518
        m = self.multiple if not self.fixed else 14
        mw = max(m, int(round(mh * w / h / m)) * m)
        return mh, mw

    @torch.inference_mode()
    def __call__(self, frames):
        _, _, h, w = frames.shape
        oh, ow = self.model_size(h, w)
        ih, iw = (self.fixed, self.fixed) if self.fixed else (oh, ow)
        x = F.interpolate(frames, size=(ih, iw), mode=self.resize_mode, align_corners=False)
        x = (x.clamp(0, 1) - self.mean) / self.std
        x = x.half() if self.half else x.float()
        if self.backend == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        out = self.model(pixel_values=x).predicted_depth
        if out.dim() == 3:
            out = out.unsqueeze(1)
        out = out.float()
        if out.shape[-2:] != (oh, ow):
            out = F.interpolate(out, size=(oh, ow), mode="bilinear", align_corners=False)
        if self.kind == "metric":          # metres -> inverse depth
            out = 1.0 / out.clamp_min(0.1)
        return out.clamp_min(0)


def _align(src, ref, samples=20000):
    """Least-squares scale+shift so src matches ref (per frame). Both (B,1,h,w)."""
    b = src.shape[0]
    s = src.reshape(b, -1)
    r = ref.reshape(b, -1)
    step = max(1, s.shape[1] // samples)
    ss, rr = s[:, ::step], r[:, ::step]
    sm, rm = ss.mean(1, keepdim=True), rr.mean(1, keepdim=True)
    cov = ((ss - sm) * (rr - rm)).mean(1, keepdim=True)
    var = ((ss - sm) ** 2).mean(1, keepdim=True).clamp_min(1e-8)
    scale = cov / var
    # if a model disagrees completely (negative correlation) fall back to range matching
    rng_s = (ss.max(1, keepdim=True).values - ss.min(1, keepdim=True).values).clamp_min(1e-6)
    rng_r = rr.max(1, keepdim=True).values - rr.min(1, keepdim=True).values
    fallback = rng_r / rng_s
    scale = torch.where(scale > 0, scale, fallback)
    shift = rm - scale * sm
    return (s * scale + shift).reshape_as(src)


def make_estimator(name, device, fp16=True, input_height=0, backend="cuda", log=print):
    """Build the right estimator for a model name (temporal ONNX model or HF transformers model).
    If the temporal model can't start, fall back to Depth Anything V2 Small so the job still runs."""
    info = MODEL_INFO.get(name, {})
    if info.get("engine") == "vda":
        try:
            from .video_depth import VideoDepthEstimator
            return VideoDepthEstimator(name, device, backend=backend, input_height=input_height, log=log)
        except Exception as e:
            from .config import MODEL_FAST
            log(f"  Video Depth Anything could not start ({type(e).__name__}: {e}); using {MODEL_FAST}.")
            name = MODEL_FAST
    if info.get("engine") == "da3":
        try:
            from .da3_depth import DA3Estimator
            return DA3Estimator(name, device, backend=backend, input_height=input_height, log=log)
        except Exception as e:
            from .config import MODEL_BEST
            log(f"  Depth Anything 3 could not start ({type(e).__name__}: {e}); using {MODEL_BEST}.")
            name = MODEL_BEST
    return DepthEstimator(name, device, fp16=fp16, input_height=input_height, backend=backend, log=log)


class BlendEstimator:
    """Weighted blend of up to 3 depth models -> one custom model.
    The first model is the reference: the others are aligned to it, then averaged by weight."""

    def __init__(self, parts, device, fp16=True, input_height=0, backend="cuda", log=print):
        if not parts:
            raise ValueError("A blend needs at least one model")
        total = sum(max(float(w), 0.0) for _, w in parts) or 1.0
        self.members = []
        for name, w in parts[:3]:
            if float(w) <= 0:
                continue
            est = make_estimator(name, device, fp16=fp16, input_height=input_height,
                                 backend=backend, log=log)
            self.members.append((est, float(w) / total))
        self.ref = self.members[0][0]
        self.temporal = any(getattr(e, "temporal", False) for e, _ in self.members)
        self.preferred_batch = min([getattr(e, "preferred_batch", 99) for e, _ in self.members])
        log("Custom blend: " + " + ".join(f"{e.name} {w:.0%}" for e, w in self.members))
        # ⚡ 10 GB+ NVIDIA cards: the models run side by side on the graphics card instead of taking turns
        vram = 0.0
        try:
            if backend == "cuda" and torch.cuda.is_available():
                vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        except Exception:
            pass
        self.parallel = len(self.members) > 1 and vram >= 10
        self._pool, self.log = None, log
        if self.parallel:
            log(f"  ⚡ the {len(self.members)} depth models run at the same time on the graphics card")

    def model_size(self, h, w):
        return self.ref.model_size(h, w)

    def reset(self):
        for e, _ in self.members:
            if hasattr(e, "reset"):
                e.reset()

    @staticmethod
    def _run(est, frames, cuts):
        if cuts is not None and getattr(est, "temporal", False):
            return est(frames, cuts=cuts)
        return est(frames)

    def _depths(self, frames, cuts):
        """Every member's depth for this batch, in member order - side by side when possible. If the
        graphics memory runs out, only the models that failed are run again, one at a time (so a
        temporal model never sees the same frames twice)."""
        n = len(self.members)
        if not getattr(self, "parallel", False):
            return [self._run(e, frames, cuts) for e, _ in self.members]
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(n, thread_name_prefix="depth-blend")

        def one(est):
            with torch.inference_mode():          # inference mode is per thread
                return self._run(est, frames, cuts)
        futs = [self._pool.submit(one, e) for e, _ in self.members]
        outs, failed = [None] * n, []
        for k, f in enumerate(futs):
            try:
                outs[k] = f.result()
            except torch.cuda.OutOfMemoryError:
                failed.append(k)
        if failed:
            self.parallel = False
            torch.cuda.empty_cache()
            self.log("  graphics memory full - the depth models now take turns")
            for k in failed:
                outs[k] = self._run(self.members[k][0], frames, cuts)
        return outs

    @torch.inference_mode()
    def __call__(self, frames, cuts=None):
        depths = self._depths(frames, cuts)
        ref = depths[0]
        out = ref * self.members[0][1]
        for (est, w), d in zip(self.members[1:], depths[1:]):
            if d.shape[-2:] != ref.shape[-2:]:
                d = F.interpolate(d, size=ref.shape[-2:], mode="bilinear", align_corners=False)
            out = out + _align(d, ref) * w
        return out.clamp_min(0)


# ================================================================ ⚡ Fast depth (3D tab)
FAST_DEPTH_EVERY = 12        # a full key frame at least every 12 frames (~0.5 s)
FAST_DEPTH_MOTION = 0.05     # ... or sooner when the picture changed this much (mean grey change, 0-1)


class FastDepth:
    """⚡ Fast mode for 3D depth (like ⚡ Fast in Colorize).

    The REFERENCE model runs on every frame (for a blend: its first model, e.g. the temporal Video Depth
    Anything, so the depth stays steady). The other, slower models run only on key frames - scene starts,
    fast motion and every FAST_DEPTH_EVERY frames. What they add to the reference there (their aligned depth
    minus the reference, smoothed) is carried to the frames in between, weaker where the picture moved.
    A single big model becomes: the fast Depth Anything V2 Small on every frame + the big model on key frames.
    Most frames cost one fast model instead of two or three big ones."""
    fast = True

    def __init__(self, ref, extras, log=print):
        """ref: estimator run on every frame; extras: [(estimator, weight)] - weights incl. the ref sum to 1."""
        self.ref, self.extras, self.log = ref, list(extras), log
        self.temporal = bool(getattr(ref, "temporal", False))
        self.preferred_batch = getattr(ref, "preferred_batch", 99)
        self.name = "⚡ Fast depth"
        self.keys = self.total = 0
        self.reset()

    def model_size(self, h, w):
        return self.ref.model_size(h, w)

    def reset(self):
        self._delta = None       # Σ w·(aligned extra − ref) at the last key frame (1,1,h,w)
        self._key_ref = None     # reference depth at that key frame
        self._key_thumb = None
        self._since = 0
        if hasattr(self.ref, "reset"):
            self.ref.reset()

    @staticmethod
    def _thumb(frames):
        g = frames.float().mean(1, keepdim=True)
        return F.interpolate(g, size=(36, 64), mode="area")

    def _run_ref(self, frames, cuts):
        if cuts is not None and getattr(self.ref, "temporal", False):
            return self.ref(frames, cuts=cuts)
        return self.ref(frames)

    @torch.inference_mode()
    def __call__(self, frames, cuts=None):
        b = frames.shape[0]
        cuts = list(cuts) if cuts is not None else [False] * b
        d0 = self._run_ref(frames, cuts)
        thumbs = self._thumb(frames)
        keys, have = [], self._delta is not None
        for i in range(b):
            moved = 1.0 if self._key_thumb is None else float((thumbs[i:i + 1] - self._key_thumb).abs().mean())
            if cuts[i] or not have or self._since >= FAST_DEPTH_EVERY or moved > FAST_DEPTH_MOTION:
                keys.append(i)
                have = True
                self._key_thumb, self._since = thumbs[i:i + 1], 0
            else:
                self._since += 1
        self.keys += len(keys)
        self.total += b
        deltas = {}
        if keys and self.extras:
            xk = frames[keys]
            rk = d0[keys]
            acc_ = None
            for est, w in self.extras:
                d = est(xk)
                if d.shape[-2:] != rk.shape[-2:]:
                    d = F.interpolate(d, size=rk.shape[-2:], mode="bilinear", align_corners=False)
                part = (_align(d, rk) - rk) * w
                acc_ = part if acc_ is None else acc_ + part
            acc_ = F.avg_pool2d(acc_, 9, stride=1, padding=4, count_include_pad=False)
            for n, i in enumerate(keys):
                deltas[i] = acc_[n:n + 1]
        out = []
        for i in range(b):
            if i in deltas:
                self._delta, self._key_ref = deltas[i], d0[i:i + 1]
                out.append(d0[i:i + 1] + self._delta)
            elif self._delta is not None:
                kr = self._key_ref
                rng = max(float(kr.max() - kr.min()), float(kr.abs().mean()) * 0.25, 1e-6)
                moved = (d0[i:i + 1] - self._key_ref).abs() / rng
                moved = F.avg_pool2d(moved, 15, stride=1, padding=7, count_include_pad=False)
                out.append(d0[i:i + 1] + self._delta * (0.4 + 0.6 * torch.exp(-moved / 0.1)))
            else:
                out.append(d0[i:i + 1])
        return torch.cat(out, 0).clamp_min(0)

    def report(self):
        if not self.total:
            return ""
        return (f"⚡ Fast depth: all depth models on {self.keys} key frames ({self.keys / self.total:.0%}); "
                "the frames in between used the fast model + the key frame's detail")


def make_fast(est, device, fp16=True, input_height=0, backend="cuda", log=print):
    """Wrap an estimator for ⚡ Fast depth. Returns est unchanged when there is nothing to speed up."""
    from .config import MODEL_FAST
    if isinstance(est, BlendEstimator):
        ref, extras = est.members[0][0], est.members[1:]
        if not extras:
            return est
        if any(getattr(e, "temporal", False) for e, _ in extras):
            log("⚡ Fast depth: a temporal model is not the first in the blend - it needs every frame, so the "
                "blend runs in full.")
            return est
        log(f"⚡ Fast depth: {ref.name} on every frame; "
            + " + ".join(getattr(e, 'name', '?') for e, _ in extras) + " on key frames")
        return FastDepth(ref, extras, log)
    if getattr(est, "temporal", False) or getattr(est, "name", "") == MODEL_FAST:
        return est                         # already one fast / temporal model on every frame
    try:
        light = make_estimator(MODEL_FAST, device, fp16=fp16, input_height=input_height, backend=backend,
                               log=log)
    except Exception as e:      # noqa
        log(f"⚡ Fast depth not available ({type(e).__name__}) - full depth on every frame.")
        return est
    log(f"⚡ Fast depth: {MODEL_FAST} on every frame; {getattr(est, 'name', 'the chosen model')} on key frames")
    return FastDepth(light, [(est, 1.0)], log)
