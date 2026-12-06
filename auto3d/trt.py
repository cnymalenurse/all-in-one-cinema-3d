# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""NVIDIA TensorRT acceleration (optional, NVIDIA only).

TensorRT compiles an AI model into an "engine" tuned for the exact graphics card, usually
2-3x faster than plain PyTorch. The first run per model and resolution builds the engine
(a few minutes); it is cached in models\\trt_cache and reused afterwards.

Used for:
  * depth models (Depth Anything etc.) - exported once to ONNX, then run through ONNX Runtime's
    TensorRT provider using zero-copy GPU buffers (IO binding);
  * the ONNX models (colorizer, Video Depth Anything) - TensorRT provider in their sessions.
Every TensorRT model is VERIFIED against the normal one on a test frame; if TensorRT is missing,
fails to build or gives different results, the normal path is used automatically."""
import glob
import os
import site
import sys

from .config import FOLDERS

CACHE = os.path.join(FOLDERS["models"], "trt_cache")
ENABLED = False          # TensorRT is not used: the program runs on plain CUDA at its fastest settings
_STATUS = None


def _add_trt_dlls():
    """pip's TensorRT wheel keeps its DLLs in site-packages\\tensorrt_libs - make them findable."""
    dirs = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        dirs += glob.glob(os.path.join(sp, "tensorrt_libs")) + glob.glob(os.path.join(sp, "tensorrt*", "lib"))
    for d in dirs:
        if os.path.isdir(d):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return dirs


def _nvinfer_present(dirs):
    """Is TensorRT 10's main library (nvinfer_10.dll) in one of the library folders or on the PATH?"""
    for d in list(dirs) + os.environ.get("PATH", "").split(os.pathsep):
        try:
            if d and glob.glob(os.path.join(d, "nvinfer_10*.dll")):
                return True
        except Exception:
            pass
    return False


def status():
    """(available, message) - checks that ONNX Runtime can really create a TensorRT session."""
    global _STATUS
    if _STATUS is not None:
        return _STATUS
    try:
        import numpy as np
        from .ort_setup import prepare
        prepare()
        import onnxruntime as ort
        if "TensorrtExecutionProvider" not in ort.get_available_providers():
            _STATUS = (False, "ONNX Runtime has no TensorRT provider (needs onnxruntime-gpu)")
            return _STATUS
        found = _add_trt_dlls()
        if sys.platform == "win32" and not _nvinfer_present(found):
            # checked BEFORE asking ONNX Runtime - otherwise it prints a long "EP Error" block
            _STATUS = (False, "TensorRT libraries not installed (nvinfer_10.dll missing) - using CUDA. "
                              "(TensorRT is not used by this version.)")
            return _STATUS
        try:
            if "torch" in sys.modules:           # torch already loaded CUDA / cuDNN (no "Skip loading" notes)
                ort.preload_dlls(cuda=False, cudnn=False)
            else:
                ort.preload_dlls()
        except Exception:
            pass
        path = _tiny_model()
        sess = ort.InferenceSession(path, providers=[("TensorrtExecutionProvider", trt_options()),
                                                     "CUDAExecutionProvider"])
        if sess.get_providers()[0] != "TensorrtExecutionProvider":
            raise RuntimeError("TensorRT libraries not found" + ("" if found else " (run Repair)"))
        sess.run(None, {"x": np.ones((1, 4), np.float32)})
        _STATUS = (True, "TensorRT ready")
    except Exception as e:      # noqa
        _STATUS = (False, f"TensorRT not available: {e}")
    return _STATUS


PROBE_IR = 8          # ONNX file format version of the test model - every ONNX Runtime since 1.10 reads it
PROBE_NAME = "probe_relu_ir8.onnx"


def _pb_varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _pb(field, value):
    """One protobuf field: int -> varint, bytes/str -> length-delimited."""
    if isinstance(value, int):
        return _pb_varint(field << 3) + _pb_varint(value)
    if isinstance(value, str):
        value = value.encode()
    return _pb_varint((field << 3) | 2) + _pb_varint(len(value)) + value


def probe_model_bytes():
    """A 1-op ONNX model (y = Relu(x), x: float[1,4]) written by hand: needs no 'onnx' package, and its file
    format version is fixed (IR 8), so a newer 'onnx' package can never make it unreadable."""
    def value_info(name):
        shape = _pb(1, _pb(1, 1)) + _pb(1, _pb(1, 4))               # dims 1 x 4
        tensor = _pb(1, 1) + _pb(2, shape)                           # elem_type FLOAT, shape
        return _pb(1, name) + _pb(2, _pb(1, tensor))                 # name, type.tensor_type
    node = _pb(1, "x") + _pb(2, "y") + _pb(4, "Relu")
    graph = _pb(1, node) + _pb(2, "probe") + _pb(11, value_info("x")) + _pb(12, value_info("y"))
    opset = _pb(1, "") + _pb(2, 17)
    return _pb(1, PROBE_IR) + _pb(7, graph) + _pb(8, opset)


MAX_IR = 10           # ONNX file format version every supported ONNX Runtime (1.16+) can read


def clamp_ir(path_or_model):
    """Files written with a newer 'onnx' / PyTorch can carry a format version (IR) the installed ONNX Runtime
    can't read ("Unsupported model IR version: 14, max supported IR version: 13"). These models use nothing
    new, so the version number is lowered. Works on a file path or a loaded ModelProto."""
    try:
        import onnx
        m = onnx.load(path_or_model) if isinstance(path_or_model, str) else path_or_model
        if m.ir_version > MAX_IR:
            m.ir_version = MAX_IR
            if isinstance(path_or_model, str):
                onnx.save(m, path_or_model)
        return m
    except Exception:
        return path_or_model


def _tiny_model():
    """The test model file (written once into the TensorRT cache folder)."""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, PROBE_NAME)
    if not os.path.exists(p):
        with open(p + ".part", "wb") as f:
            f.write(probe_model_bytes())
        os.replace(p + ".part", p)
    return p


def workspace_bytes():
    """TensorRT's building space: a fifth of the graphics memory, 1-4 GB (an 8 GB card gets 1.6 GB - 4 GB ran out
    of memory there while other colour models were loaded)."""
    try:
        import torch
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory
            return int(min(4 * 1024 ** 3, max(1024 ** 3, vram * 0.2)))
    except Exception:
        pass
    return 1536 * 1024 ** 2


def trt_options(profile=None, fp16=True):
    os.makedirs(CACHE, exist_ok=True)
    o = {"trt_fp16_enable": bool(fp16), "trt_engine_cache_enable": True, "trt_engine_cache_path": CACHE,
         "trt_timing_cache_enable": True, "trt_timing_cache_path": CACHE,
         "trt_max_workspace_size": workspace_bytes(), "trt_builder_optimization_level": 3}
    if profile:   # dynamic batch: (input name, (c,h,w), max batch)
        name, chw, mx = profile
        shp = lambda b: f"{name}:{b}x" + "x".join(str(v) for v in chw)
        o.update(trt_profile_min_shapes=shp(1), trt_profile_opt_shapes=shp(mx), trt_profile_max_shapes=shp(mx))
    return o


# what worked for each model on this PC: "fp16" (fastest), "fp32" (full precision - for models like
# DDColor Artistic whose layer-norms overflow in half precision) or "cuda" (no TensorRT) - so a model that
# can't use TensorRT isn't rebuilt (minutes) at every start
CHOICES = os.path.join(CACHE, "trt_choices_v2.json")      # v2: judged on the average difference


def _model_key(path, profile=None):
    try:
        st = os.stat(path)
        return f"{os.path.basename(path)}|{st.st_size}|{int(st.st_mtime)}|{'batch' if profile else 'single'}"
    except OSError:
        return os.path.basename(path)


def choice(path, profile=None):
    try:
        import json
        with open(CHOICES, encoding="utf-8") as f:
            return json.load(f).get(_model_key(path, profile))
    except Exception:
        return None


def remember(path, mode, profile=None):
    try:
        import json
        d = {}
        if os.path.exists(CHOICES):
            with open(CHOICES, encoding="utf-8") as f:
                d = json.load(f)
        d[_model_key(path, profile)] = mode
        os.makedirs(CACHE, exist_ok=True)
        with open(CHOICES, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
    except Exception:
        pass


def providers(vendor, profile=None, fp16=True):
    """Provider list for an ONNX Runtime session: TensorRT first when enabled and working (switched off)."""
    if ENABLED and vendor == "nvidia" and status()[0]:
        return [("TensorrtExecutionProvider", trt_options(profile, fp16)),
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
    return None


# ---------------------------------------------------------------- depth models via TensorRT
class TrtDepth:
    """Wraps a DepthEstimator: same __call__, but the network runs as a TensorRT engine."""

    def __init__(self, est, h, w, max_batch, log=print):
        import torch
        from .ort_setup import prepare
        prepare()
        import onnxruntime as ort
        self.est, self.h, self.w, self.max_batch = est, h, w, max(1, max_batch)
        safe = "".join(c if c.isalnum() else "_" for c in est.info["repo"])
        onnx_path = os.path.join(CACHE, f"{safe}_{h}x{w}.onnx")
        os.makedirs(CACHE, exist_ok=True)
        if not os.path.exists(onnx_path):
            log(f"TensorRT: exporting {est.name} at {w}x{h} (one time)...")
            self._export(onnx_path)
        log("TensorRT: building the engine for your GPU - the first time takes a few minutes...")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 4          # TensorRT's own build messages are not shown (result is checked)
        from .colorize import _quiet_build
        self.sess = _quiet_build(lambda: ort.InferenceSession(onnx_path, sess_options=so, providers=[
            ("TensorrtExecutionProvider", trt_options(("pixel_values", (3, h, w), self.max_batch))),
            "CUDAExecutionProvider"]))
        if self.sess.get_providers()[0] != "TensorrtExecutionProvider":
            raise RuntimeError("TensorRT provider did not start")
        self.out_name = self.sess.get_outputs()[0].name
        self.torch = torch
        self._verify(log)

    def _export(self, path):
        import torch
        model = self.est.model.float()

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, pixel_values):
                d = self.m(pixel_values=pixel_values).predicted_depth
                return d.unsqueeze(1) if d.dim() == 3 else d
        x = torch.randn(1, 3, self.h, self.w, device=self.est.device)
        tmp = path + ".part"
        torch.onnx.export(Wrap(model), (x,), tmp, input_names=["pixel_values"], output_names=["depth"],
                          dynamic_axes={"pixel_values": {0: "batch"}, "depth": {0: "batch"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
        clamp_ir(tmp)
        os.replace(tmp, path)
        if self.est.half:
            self.est.model.half()

    def _run(self, x):
        """x: (B,3,h,w) normalised CUDA tensor -> (B,1,oh,ow) float32 CUDA tensor.
        Input and output stay on the GPU (IO binding into torch memory - no copies)."""
        import numpy as np
        torch = self.torch
        x = x.float().contiguous()
        if getattr(self, "out_chw", None) is None:          # first call: learn the output shape
            out = self.sess.run(None, {"pixel_values": x.cpu().numpy()})[0]
            self.out_chw = tuple(out.shape[1:])
            return torch.from_numpy(out).to(x.device)
        y = torch.empty((x.shape[0],) + self.out_chw, dtype=torch.float32, device=x.device)
        io = self.sess.io_binding()
        dev = x.device.index or 0
        io.bind_input("pixel_values", "cuda", dev, np.float32, tuple(x.shape), x.data_ptr())
        io.bind_output(self.out_name, "cuda", dev, np.float32, tuple(y.shape), y.data_ptr())
        torch.cuda.synchronize(x.device)
        self.sess.run_with_iobinding(io)
        return y

    def _verify(self, log):
        import torch
        g = torch.linspace(0, 1, self.w, device=self.est.device)
        img = torch.stack([g.view(1, -1).expand(self.h, -1), g.flip(0).view(1, -1).expand(self.h, -1),
                           torch.full((self.h, self.w), 0.4, device=self.est.device)]).unsqueeze(0)
        ref = self.est(img)
        self(img)              # first call learns the output shape
        got = self(img)        # second call uses the zero-copy GPU path that real frames use
        err = float((ref - got).abs().mean() / (ref.abs().mean() + 1e-6))
        if not err < 0.03:
            raise RuntimeError(f"TensorRT output differs ({err:.3f})")
        log(f"TensorRT: {self.est.name} engine verified (difference {err:.4f})")

    def model_size(self, h, w):
        return self.est.model_size(h, w)

    def __call__(self, frames):
        import torch
        import torch.nn.functional as F
        est = self.est
        _, _, h, w = frames.shape
        oh, ow = est.model_size(h, w)
        if (oh, ow) != (self.h, self.w) or est.fixed:
            return est(frames)                  # a different shape -> normal path
        x = F.interpolate(frames, size=(oh, ow), mode=est.resize_mode, align_corners=False)
        x = (x.clamp(0, 1) - est.mean) / est.std
        outs = []
        for i in range(0, x.shape[0], self.max_batch):
            outs.append(self._run(x[i:i + self.max_batch]))
        out = torch.cat(outs).float()
        if out.shape[-2:] != (oh, ow):
            out = F.interpolate(out, size=(oh, ow), mode="bilinear", align_corners=False)
        if est.kind == "metric":
            out = 1.0 / out.clamp_min(0.1)
        return out.clamp_min(0)


def wrap_depth(est, frame_h, frame_w, max_batch, log=print):
    """Return a TensorRT version of `est` for this movie size, or `est` itself if not possible."""
    if not ENABLED or getattr(est, "backend", "") != "cuda" or not hasattr(est, "model") or est.fixed:
        return est
    ok, msg = status()
    if not ok:
        log(msg + " - using normal PyTorch.")
        return est
    try:
        h, w = est.model_size(frame_h, frame_w)
        return TrtDepth(est, h, w, max_batch, log)
    except Exception as e:      # noqa
        log(f"TensorRT could not be used for {est.name} ({type(e).__name__}: {str(e)[:160]}) "
            "- using normal PyTorch.")
        return est


if __name__ == "__main__":
    print(status())
    sys.exit(0)
