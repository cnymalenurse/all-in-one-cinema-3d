# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""AI colorization of black & white video (DDColor via ONNX Runtime).

Per frame: keep the original full-resolution lightness (L), let the AI predict the colour (a/b)
at 512x512, smooth colour over time (motion-aware, reset at scene cuts), recombine, encode."""
import glob
import json
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import ffmpeg_io as fio
from . import hardware
from .analyzer import SceneCutDetector
from .colorspace import DEFAULT_STYLE, STYLES, grade, gray_rgb_from_L, lab_to_rgb, rgb_to_lab
from .config import FOLDERS, MAX_SIZE_GB, MIN_SIZE_GB
from . import accelerator as acc
from .live import LiveFeed

COLOR_DIR = os.path.join(FOLDERS["models"], "colorize")

# Built-in, verified model. Extra DDColor-format ONNX files dropped into models\colorize are listed too.
COLOR_MODELS = {
    "🤖 Claude Colorizer AI (most realistic)": dict(
        kind="claude", size=512, size_gb=1.4, license="this program (uses the free models below)",
        note="This program's own colorizer: runs DDColor Tiny, DDColor Artistic (6 GB+ GPU) and DeOldify "
             "(built in) together and combines them pixel by pixel - agreeing models win, unreal colours are held back, "
             "faces get realistic skin, colours follow the edges. Learns from your example photos of people "
             "and objects. About 2-3x slower than one model."),
    "DDColor-L (large, most photo-realistic)": dict(
        kind="ddcolor_torch", repo="piddnad/DDColor-models", file="ddcolor_modelscope.pth", size=512, size_gb=0.91,
        license="Apache-2.0",
        note="The full-size DDColor trained for real photos (ModelScope version) - the most natural colours of "
             "the DDColor family. Runs in PyTorch; needs a GPU with about 4 GB+."),
    # hidden=True: not offered in the menus / example window any more, but still installed and used INSIDE
    # 🤖 Claude Colorizer AI (DDColor Tiny also colours the frames between key frames in ⚡ Fast mode)
    "DDColor Tiny (recommended)": dict(
        repo="edgetools/ddcolor", file="ddcolor-tiny-fp16.onnx", size=512, size_gb=0.14,
        license="Apache-2.0", hidden=True,
        note="Natural, photo-realistic colours. Fast. Input 512x512, colour only - full sharpness is kept."),
    "DDColor Artistic (large, richer colours)": dict(
        repo="OwlMaster/AllFilesRope", file="ddcolor_artistic.onnx", size=512, size_gb=0.98,
        license="Apache-2.0 (DDColor weights)", kind="ddcolor",
        note="The big DDColor model trained for more vivid, artistic colour. Best on clothing, sets and "
             "landscapes; needs a GPU with 6 GB+."),
    # DeOldify ONNX exports from FaceFusion's public model repo (MIT, by Jason Antic); the earlier
    # thookham/DeOldify repo was taken offline (HTTP 401). Input format is detected automatically.
    "DeOldify Artistic (classic, warm)": dict(
        repo="facefusion/models-3.0.0", file="deoldify_artistic.onnx", size=256, size_gb=0.26, license="MIT",
        kind="deoldify", hidden=True,
        note="The well-known DeOldify look: warm, film-like colour with strong skin tones. A good second "
             "opinion when DDColor's colours look too modern."),
    "DeOldify Stable (calm, fewer glitches)": dict(
        repo="facefusion/models-3.0.0", file="deoldify_stable.onnx", size=256, size_gb=0.87, license="MIT",
        kind="deoldify",
        note="DeOldify's steadier model: calmer, more natural colour with fewer odd patches - good for "
             "portraits and landscapes."),
}


ERA_STRENGTH = 0.7                 # 🎞 the era look is applied gently on top of the chosen style


@dataclass
class ColorSettings:
    model: str = "🤖 Claude Colorizer AI (most realistic)"
    style: str = DEFAULT_STYLE   # one of colorspace.STYLES
    profile: str = ""            # reference colorizer profile (see color_profiles.py)
    profile_strength: float = 0.8
    speed: str = "Balanced"      # Turbo engine mode
    saturation: float = 1.0      # 0.5 .. 1.6
    stability: float = 0.6       # 0 = none .. 0.9 = very smooth colour over time
    green_fix: bool = True       # 🟢 remove the weak green haze colour models leave on skin / clothing / walls
    follow_motion: bool = True   # 🏃 colours travel with moving things (optical flow) - motion_colour.py
    remember_people: bool = True  # 👤 each person keeps their skin / clothing colours (face recognition)
    scene_anchor: bool = True     # ⚓ each scene follows its surest frame (scene_anchor.py)
    light_aware: bool = True      # 💡 night / candle-light / daylight colour (lighting.py)
    realvis_refs: bool = False    # 🎨 scene pictures (automatic step 6) also coloured by RealVisXL - best, slower
    redo_weak: bool = True        # 🔁 weak scene pictures are coloured again with other models, best one kept
    era: str = "Auto (from the file name / year)"   # 🎞 film-stock colour of the film's decade (era.py)
    warmth: float = 0.0          # -1 cool .. +1 warm tint
    force_gray: bool = True      # strip any existing colour first
    auto_correct: bool = True    # ✓ automatic colour correction after the AI (autocolor.py)
    color_fix: str = "✓ Natural (recommended)"   # its preset (colorfix.PRESETS) - Off = no correction
    cc_intensity: float = 1.0        # 🎚 how strongly that correction is applied: 0 = none, 1 = normal, 2 = double
    ref_auto: bool = False           # ⚡ make/use this video's Reference Image profile automatically
    time_offset: float = 0.0         # ✂ trim / 🧪 quick test: where the processed clip starts in the film (s)
    pins_video: str = ""             # 📍 the film whose colour pins apply (for cut-out clips: the original)
    scene_refs: str = ""             # 🎬 per-scene colour references (.json from scene_refs.py)
    scene_tweaks: list = field(default_factory=list)  # 🎬 per-scene look: [[start s, end s, warmth +/-, colour x]]
    hdr: int = 0                     # 0 = SDR; 300/600/1000 = SDR->HDR10 output with that peak (final file only)
    claude_fast: bool = True         # ⚡ Fast: Claude Colorizer AI in full only on key frames (see FAST_EVERY)
    ref_engine: str = ""             # (kept for old settings files; the reference frame uses Claude Colorizer AI)
    ref_video: str = ""              # original video name for the profile (All-in-One in-between files)
    scene_color: list = field(default_factory=list)   # (old settings files; the scene colour editor was removed)
    output_format: str = "mp4"
    target_size_gb: float = 4.0      # 1.5-15 GB (🤖 Auto: the recommended size per video)
    encoder: str = "auto"
    device: str = "auto"
    segment_seconds: int = 300
    then_3d: bool = False        # convert the colorized result to 3D afterwards
    bitrate_override: float = 0  # used for high-quality intermediate files (All-in-One)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "ColorMNet" in str(d.get("model", "")):       # removed model in an old settings file / queue / recipe
            d["model"] = cls.__dataclass_fields__["model"].default
        return cls(**d)


class Cancelled(Exception):
    pass


def is_black_and_white(path, samples=12):
    """True if the video has (almost) no colour - checked on sample frames."""
    info = fio.probe(path)
    sat = []
    times = [info.duration * (0.05 + 0.9 * i / max(samples - 1, 1)) for i in range(samples)]
    for f in fio.read_frames_at(info, times, workers=6):
        if f is not None:
            # average 8x8 blocks first: colour speckle from grain / tape noise cancels out, real colour stays
            h, w = (f.shape[0] // 8) * 8, (f.shape[1] // 8) * 8
            x = f[:h, :w].astype(np.float32).reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3)) / 255.0
            sat.append(float((x.max(2) - x.min(2)).mean()))
    return bool(sat) and float(np.median(sat)) < 0.035


def list_models():
    models = dict(COLOR_MODELS)
    for path in sorted(glob.glob(os.path.join(COLOR_DIR, "*.onnx"))):
        name = os.path.basename(path)
        if name in [m.get("file") for m in COLOR_MODELS.values()]:
            continue
        models[f"Custom: {name}"] = dict(path=path, size=512, size_gb=os.path.getsize(path) / 1e9,
                                         license="your file", note="DDColor-format ONNX model you added.")
    return models


def choices():
    """The colour models offered in the menus and the example window (not the hidden helper models)."""
    return {k: v for k, v in list_models().items() if not v.get("hidden")}


def allow_download():
    """False in the program: colour models are installed by install.bat / download_models.bat and never
    downloaded while colorizing (config.ALLOW_COLOUR_DOWNLOAD)."""
    from . import config
    return bool(getattr(config, "ALLOW_COLOUR_DOWNLOAD", True))


class ModelMissing(RuntimeError):
    pass


def missing_models():
    """Colour items that are NOT installed: [(name, size GB)] (empty = everything is here)."""
    out = []
    for name, info in COLOR_MODELS.items():
        kind = info.get("kind")
        if kind == "claude" or "path" in info:
            continue
        if model_path(name, download=False) is None:
            out.append((name, info.get("size_gb", 0)))
    try:
        from .facerestore import FACE_DIR, YUNET
        p = os.path.join(FACE_DIR, YUNET)
        if not (os.path.exists(p) and os.path.getsize(p) > 100_000):
            out.append(("Face finder (YuNet)", 0.001))
    except Exception:
        pass
    return out


def model_path(name, download=True, log=print):
    info = list_models().get(name) or COLOR_MODELS["DDColor Tiny (recommended)"]
    if info.get("kind") == "claude":          # made of the other models: get those
        from .claude_color import MEMBERS
        paths = [model_path(m, download=download, log=log) for m, _, need, _ in MEMBERS if need == 0]
        return paths[0]
    if "path" in info:
        return info["path"]
    os.makedirs(COLOR_DIR, exist_ok=True)
    local = os.path.join(COLOR_DIR, info["file"])
    if os.path.exists(local) and os.path.getsize(local) > 1_000_000:
        return local
    if not download:
        return None
    if not allow_download():
        raise ModelMissing(f"{name} is not installed - run download_models.bat (or Repair) to install the "
                           "colour models; they are not downloaded while colorizing.")
    log(f"Colorization model {name} (~{info['size_gb']:.2f} GB) is not on this PC yet - downloading it once...")
    from .hfget import hf_file          # resumable, with progress and timeouts (never hangs silently)
    return hf_file(info["repo"], info["file"], local, log=log, what=name.split(" (")[0])


def is_downloaded(name):
    return model_path(name, download=False) is not None


_SESSIONS = {}
_TRT_NOTE = []


FAST_EVERY = 24          # ⚡ Fast mode: a full Claude Colorizer key frame at least every 24 frames (~1 s)
FAST_MOTION = 5.0        # ... or sooner when the picture changed this much (mean brightness change, 0-100)


# plain CUDA at its fastest: cuDNN measures every convolution method once per frame size and keeps the fastest
# (EXHAUSTIVE), may use as much scratch memory as the fastest methods need (max workspace), TF32 maths on RTX
CUDA_OPTIONS = {"cudnn_conv_algo_search": "EXHAUSTIVE", "cudnn_conv_use_max_workspace": "1",
                "use_tf32": "1", "do_copy_in_default_stream": True}
VRAM_GB = 0.0            # set by the Colorizer from the detected graphics card


def cuda_options(vram_gb=None):
    """CUDA settings for ONNX Runtime. Cards with less than 12 GB (e.g. 8 GB laptops) must not let every model
    grab as much scratch memory as it likes, or several colour models together (Claude Colorizer AI) run out of
    graphics memory: no max workspace, and memory is reserved only as needed (not in doubling steps)."""
    v = float(VRAM_GB if vram_gb is None else vram_gb) or 0.0
    if v >= 12:
        return dict(CUDA_OPTIONS)
    return dict(CUDA_OPTIONS, cudnn_conv_use_max_workspace="0", arena_extend_strategy="kSameAsRequested")


_OOM_WORDS = ("out of memory", "outofmemory", "failed to allocate", "bfcarena", "alloc_failed",
              "cudaerrormemoryallocation", "not enough gpu memory", "e_outofmemory", "cudnn_status_alloc_failed")


def is_oom(e):
    """Graphics memory full - from PyTorch OR ONNX Runtime (which raises its own error types)."""
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or \
        any(w in str(e).lower() for w in _OOM_WORDS)


def release_gpu():
    """Give back the graphics memory of colour models that are not in use any more (e.g. after the example
    window coloured one frame with EVERY model): cached sessions and their parallel copies."""
    import gc
    _COPIES.clear()
    _SESSIONS.clear()
    try:
        from . import color_batch
        color_batch._CACHE.clear()                 # batch copies of the models
    except Exception:
        pass
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _trt_matches(trt_sess, path, profile=None):
    """TensorRT must give the same colours as plain CUDA before it is used. Returns (ok, average difference)."""
    try:
        import onnxruntime as ort
        from .color_batch import _probe_input
        inp = trt_sess.get_inputs()[0]
        dtype = np.float16 if "float16" in inp.type else np.float32
        x = _probe_input(inp.shape, dtype, 1)
        ref = ort.InferenceSession(path, providers=[("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"])
        y1 = np.asarray(ref.run(None, {inp.name: x})[0], np.float32)
        y2 = np.asarray(trt_sess.run(None, {inp.name: x})[0], np.float32)
        if y1.shape != y2.shape or not np.isfinite(y2).all():
            return False, float("inf")
        scale = float(np.abs(y1).max()) + 1e-6
        diff = np.abs(y2 - y1) / scale
        worst, mean = float(diff.max()), float(diff.mean())
        # judged on the AVERAGE difference (< 1 %) plus a limit for the worst single value (< 15 %):
        # one stray value in half precision (e.g. DeOldify: worst 5.3 %, average far below 1 %) is invisible,
        # an overflow (DDColor Artistic in half precision: 73 % off) is not
        return (mean < 0.01 and worst < 0.15), mean
    except Exception:      # noqa
        return False, float("inf")


def _quiet_build(make):
    """While TensorRT builds an engine it tries many ways of doing each step and logs every one that doesn't
    fit in the graphics memory ("OutOfMemory (Requested size was 5351931904 bytes)") before choosing one that
    does - harmless but alarming. Those internal messages are hidden during the build; the program checks the
    result itself (colour check against CUDA, CUDA if the build fails) and logs that plainly."""
    import onnxruntime as ort
    try:
        ort.set_default_logger_severity(4)
    except Exception:
        pass
    try:
        return make()
    finally:
        try:
            ort.set_default_logger_severity(3)
        except Exception:
            pass


_COPIES = {}


def _session_copies(path, vendor, first, n, log=print):
    """[first] + (n-1) extra sessions of the same model (own graphics-card streams). They belong to the
    colorizer that asked for them and are freed with it (never kept in a cache: that filled the graphics
    memory of 8 GB cards after the example window had used every model)."""
    out = [first]
    for _ in range(n - 1):
        try:
            out.append(_new_session(path, vendor, lambda m: None))
        except Exception:
            break
    return out


def _parallel(fn, sessions, items):
    """fn(session, item) for every item, spread over the sessions (one thread each), results in order."""
    if len(sessions) < 2 or len(items) < 2:
        return [fn(sessions[0], it) for it in items]
    from concurrent.futures import ThreadPoolExecutor
    k = len(sessions)
    with ThreadPoolExecutor(k) as ex:
        futs = [ex.submit(lambda j: [fn(sessions[j], items[i]) for i in range(j, len(items), k)], j)
                for j in range(k)]
        parts = [f.result() for f in futs]
    out = [None] * len(items)
    for j, res in enumerate(parts):
        for n, i in enumerate(range(j, len(items), k)):
            out[i] = res[n]
    return out


def make_session(path, vendor, log=print):
    """ONNX Runtime session on the best provider for this GPU (cached - building one takes seconds)."""
    key = (path, vendor)
    if key not in _SESSIONS:
        _SESSIONS.clear()
        _SESSIONS[key] = _new_session(path, vendor, log)
    return _SESSIONS[key]


def _new_session(path, vendor, log=print, profile=None):
    from .ort_setup import prepare
    prepare()                     # CUDA / cuDNN DLLs from PyTorch for ONNX Runtime
    import onnxruntime as ort
    avail = ort.get_available_providers()
    from . import trt
    trt_prov = trt.providers(vendor, profile)
    if trt_prov:      # TensorRT first (checked against CUDA), CUDA as backup
        name = os.path.basename(path)
        known = trt.choice(path, profile)
        modes = {"fp16": ["fp16"], "fp32": ["fp32"], "cuda": []}.get(known, ["fp16", "fp32"])
        compared = 0                 # TensorRT versions that were built AND gave different colours
        for mode in modes:
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.log_severity_level = 4            # TensorRT's own build messages are not shown
                sess = _quiet_build(lambda: ort.InferenceSession(
                    path, sess_options=so, providers=trt.providers(vendor, profile, fp16=(mode == "fp16"))))
                if sess.get_providers()[0] != "TensorrtExecutionProvider":
                    # TensorRT could not build here (e.g. graphics memory full) - try again next time
                    log(f"{name}: TensorRT could not be built this time - using CUDA (tried again next start)")
                    break
                ok, err = _trt_matches(sess, path, profile)
                if ok:
                    trt.remember(path, mode, profile)
                    log(f"{name}: running on TensorRT{' (full precision)' if mode == 'fp32' else ''} "
                        f"(checked against CUDA, error {err:.4f})")
                    return sess
                compared += 1
                if mode == "fp16":
                    log(f"{name}: TensorRT half precision differs from CUDA ({err:.3f}) - trying full precision")
                del sess
            except Exception as e:      # noqa
                log(f"{name}: TensorRT {mode} not possible this time ({type(e).__name__}) - tried again next start")
        if compared == len(modes) and modes:          # only a real colour mismatch is remembered
            trt.remember(path, "cuda", profile)
            log(f"{name}: TensorRT doesn't match CUDA for this model - using CUDA (remembered, not tried again)")
    if vendor == "nvidia" and "CUDAExecutionProvider" in avail:
        # EXHAUSTIVE: cuDNN times its convolution methods once per frame size and keeps the fastest
        wanted = [("CUDAExecutionProvider", cuda_options()), "CPUExecutionProvider"]
    elif "DmlExecutionProvider" in avail:
        wanted = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        wanted = ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if wanted[0] == "DmlExecutionProvider":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(path, sess_options=so, providers=wanted)
    used = sess.get_providers()[0]
    log(f"Colorizer running on {used.replace('ExecutionProvider', '')}")
    if used == "CPUExecutionProvider" and vendor in ("nvidia", "amd", "intel"):
        log("  (GPU provider not available - colorizing on CPU is much slower; run Repair)")
    return sess


def _settings_sig(s, input_path=""):
    """What decides the look of the colorized blocks (so resumed blocks are only reused for the same look)."""
    import dataclasses
    import hashlib
    try:
        d = dataclasses.asdict(s)
    except Exception:       # noqa
        d = dict(getattr(s, "__dict__", {}))
    for k in ("target_size_gb", "bitrate_override", "encoder", "output_format", "segment_seconds"):
        d.pop(k, None)                                  # size / encoder do not change the colours
    try:                                                # 📍 changed pins change the look too
        from .colour_pins import pins_file
        pf = pins_file(getattr(s, "pins_video", "") or getattr(s, "ref_video", "") or input_path)
        d["_pins"] = os.path.getmtime(pf) if os.path.exists(pf) else 0
    except Exception:       # noqa
        pass
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _same_settings_or_restart(parts_dir, s, input_path, log=print):
    """♻ A stopped job resumes from its finished blocks - but only when it is coloured the same way. Changed
    settings (another model / style / pins): the old blocks are removed and colouring starts from the beginning."""
    sp = os.path.join(parts_dir, "settings.sig")
    sig = _settings_sig(s, input_path)
    try:
        old = open(sp, encoding="utf-8").read().strip() if os.path.exists(sp) else None
    except OSError:
        old = None
    if old is not None and old != sig:
        n = 0
        for f in os.listdir(parts_dir):
            if f.startswith("part_") and (f.endswith(".mp4") or f.endswith(".done")):
                try:
                    os.remove(os.path.join(parts_dir, f))
                    n += f.endswith(".mp4")
                except OSError:
                    pass
        if n:
            log(f"♻ The colour settings changed since this video was stopped - {n} finished block(s) of the old "
                "look are not reused; colouring starts from the beginning.")
    try:
        with open(sp, "w", encoding="utf-8") as f:
            f.write(sig)
    except OSError:
        pass


class Colorizer:
    def __init__(self, settings: ColorSettings, log=print, progress=None, stop_event=None):
        self.s = settings
        self.log = log
        self.progress = progress or (lambda **k: None)
        self.stop = stop_event or threading.Event()
        self.hw = hardware.detect(settings.device)
        global VRAM_GB
        VRAM_GB = float(self.hw.vram_gb or 0)
        self.device = self.hw.device
        self.kind = list_models().get(settings.model, {}).get("kind", "ddcolor")
        if self.kind == "claude":        # 🤖 our own colorizer: several models combined (claude_color.py)
            from .claude_color import ClaudeColorizer

            def member(name):
                ms = ColorSettings.from_dict(dict(settings.to_dict(), model=name, style=DEFAULT_STYLE, profile=""))
                return Colorizer(ms, log=lambda m: None if m.startswith("Colorizer running") else log(m),
                                 stop_event=self.stop)
            self.ensemble = ClaudeColorizer(self.hw.vram_gb or 4, log, member)
            self.fast = bool(getattr(settings, "claude_fast", True)) and self.ensemble.tiny is not None
            if self.fast:
                log(f"  ⚡ Fast mode: all colour models on key frames (scene starts, motion, every {FAST_EVERY} "
                    "frames); DDColor Tiny + the key frame's colours in between")
            # bigger batches keep every CPU core and the graphics card busy (see claude_color.batch_for_vram)
            self.size, self.batch_session, self.max_batch = 512, None, self.ensemble.batch
        elif self.kind == "ddcolor_torch":   # DDColor-L in PyTorch (thirdparty/ddcolor)
            from .color_torch import DDColorL
            self.tnet = DDColorL(model_path(settings.model, log=log), self.device, log)
            self.size, self.batch_session, self.max_batch = 512, None, 1
        elif self._tuned_tiny(settings, log):   # 🌙 DDColor Tiny fine-tuned on your approved films
            pass
        else:
            path = model_path(settings.model, log=log)
            self.session = make_session(path, self.hw.vendor, log)
            self.inp = self.session.get_inputs()[0]
            self.size = 512
            shp = self.inp.shape
            if len(shp) == 4 and isinstance(shp[2], int) and shp[2] > 0:
                self.size = shp[2]
            self.fixed_batch = not (isinstance(shp[0], str) or shp[0] is None) and shp[0] == 1
            self.np_dtype = np.float16 if "float16" in self.inp.type else np.float32
            if self.kind == "deoldify":
                if not (isinstance(shp[2], int) and shp[2] > 0):
                    self.size = list_models().get(settings.model, {}).get("size", 512)
                self._calibrate_rgb_model(log)
            # batched mode: several frames per GPU call (verified copy of the model, else 1 at a time)
            self.batch_session, self.max_batch = None, 1
            if self.fixed_batch or not isinstance(shp[0], int):
                from .color_batch import batched_session
                self.batch_session, self.max_batch = batched_session(path, self.hw.vendor, self.session,
                                                                     self.hw.vram_gb, log)
            # a model that only takes 1 frame per call (e.g. DDColor Tiny): several copies of it on the
            # graphics card, each colouring its own frame at the same time
            self.par_sessions = []
            if self.batch_session is None and self.kind == "ddcolor" and self.hw.vendor == "nvidia":
                v = float(self.hw.vram_gb or 0)
                big = os.path.getsize(path) > 300_000_000         # e.g. DDColor Artistic (1 GB)
                # 8 GB cards: only 2 copies of the small model, never copies of a big one (memory)
                n = (2 if v >= 12 else 1) if big else (3 if v >= 10 else 2 if v >= 4 else 1)
                self.par_sessions = _session_copies(path, self.hw.vendor, self.session, n, log)
                if len(self.par_sessions) > 1:
                    log(f"  {os.path.basename(path)}: {len(self.par_sessions)} copies colour frames side by side")
        self.prev_ab = None
        self.prev_Ls = None
        # option 9 "Reference Image": natural grade steered by the colorized reference frame
        from .color_profiles import REF_PROFILE, has_reference
        if self.s.style == REF_PROFILE:
            if has_reference():
                self.s.profile = REF_PROFILE
                self.s.profile_strength = self.s.profile_strength or 0.8
            self.s.style = DEFAULT_STYLE
        self.gate = None          # Turbo engine (set during video processing)
        self.last_ab = None
        from .autocolor import AutoColor
        from .colorfix import OFF, autocolor_params
        preset = getattr(settings, "color_fix", "") if getattr(settings, "auto_correct", True) else OFF
        params = autocolor_params(preset, float(getattr(settings, "cc_intensity", 1.0) or 0.0)) \
            if preset != OFF else None
        self.autocolor = AutoColor(params) if params else None
        fio.HWDEC = acc.SPEED_MODES.get(settings.speed, acc.SPEED_MODES[acc.DEFAULT_SPEED])["hwdec"]
        fio.ENC_SPEED = settings.speed
        self._small = None

    # ------------------------------------------------------------ RGB-output models (DeOldify)
    _PREP = {"255": (lambda g: g * 255.0, lambda y: y / 255.0),
             "01": (lambda g: g, lambda y: y),
             "imagenet": (lambda g: (g - np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1))
                          / np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1),
                          lambda y: y * np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
                          + np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1))}

    def _run_rgb(self, gray01, mode, bgr, sess=None):
        pre, post = self._PREP[mode]
        x = gray01[:, ::-1] if bgr else gray01
        y = (sess or self.session).run(None, {self.inp.name: pre(np.ascontiguousarray(x)).astype(self.np_dtype)})[0]
        y = post(np.asarray(y, np.float32))
        return y[:, ::-1] if bgr else y

    def _calibrate_rgb_model(self, log):
        """These exports differ in input scaling / channel order and don't document it. Try each
        convention on a test picture: the right one gives back the same brightness it was given."""
        S = self.size
        yy, xx = np.mgrid[0:S, 0:S] / S
        g = (0.5 + 0.45 * np.sin(7 * xx) * np.cos(5 * yy)).astype(np.float32)      # full contrast range
        gray = np.repeat(g[None, None], 3, 1)
        best, best_err = None, 1e9
        for mode in ("255", "01", "imagenet"):
            for bgr in (True, False):
                try:
                    out = self._run_rgb(gray, mode, bgr)
                except Exception:
                    continue
                lum = (out[0] * np.array([0.299, 0.587, 0.114], np.float32).reshape(3, 1, 1)).sum(0)
                if not np.isfinite(out).all():
                    continue
                corr = float(np.corrcoef(lum.ravel(), g.ravel())[0, 1]) if lum.std() > 1e-6 else 0.0
                err = float(np.abs(lum - g).mean()) + max(0.0, 0.9 - corr)   # must follow the picture
                if err < best_err - 0.003:       # clearly better; on a tie keep the more common convention
                    best, best_err = (mode, bgr), err
        if best is None or best_err > 0.15:
            raise RuntimeError(f"Could not work out how to use this model (error {best_err:.2f})")
        self.rgb_mode = best
        log(f"  {self.s.model}: input {best[0]} {'BGR' if best[1] else 'RGB'} (brightness error {best_err:.3f})")

    def _tuned_tiny(self, settings, log):
        """🌙 DDColor Tiny -> its fine-tuned version (finetune.py), when there is one, it is switched on and an
        NVIDIA card is used. Anything wrong: the normal DDColor Tiny (False)."""
        if not str(settings.model).startswith("DDColor Tiny") or not str(self.device).startswith("cuda"):
            return False
        try:
            from .finetune import use_tuned
            p = use_tuned()
            if not p:
                return False
            from .color_torch import DDColorTinyTuned
            self.tnet = DDColorTinyTuned(p, self.device, log)
        except Exception as e:      # noqa
            log(f"  🌙 fine-tuned DDColor Tiny not used ({type(e).__name__}) - the normal one is used")
            return False
        self.kind = "ddcolor_torch"
        self.size, self.batch_session, self.max_batch = 512, None, 4
        return True

    # ------------------------------------------------------------ core
    def _predict_ab(self, gray_small, src=None, cuts=None):
        """gray_small (B,3,S,S) torch -> ab (B,2,S,S) torch. 🎓 Every engine's colours are corrected with what the
        colour tutor taught it (engine_tutor.py) - on its own and as a member of Claude Colorizer AI."""
        ab = self._predict_ab_raw(gray_small, src, cuts) if cuts is not None else self._predict_ab_raw(gray_small,
                                                                                                    src)
        if self.kind == "claude" or getattr(self, "_tutor_off", False):
            return ab
        try:
            from . import engine_tutor as ET
            L = rgb_to_lab(gray_small.float().clamp(0, 1))[:, :1]
            if L.shape[-2:] != ab.shape[-2:]:
                L = F.interpolate(L, size=ab.shape[-2:], mode="bilinear", align_corners=False)
            out = ET.correct_torch(self.s.model, L, ab.float()).to(ab.dtype)
            if out is not ab and getattr(self, "_tutor_said", None) != self.s.model:
                self._tutor_said = self.s.model
                self.log(f"🎓 {self.s.model}: corrected with what Claude Colorizer AI taught it.")
            return out
        except Exception:       # noqa  (the tutor never stops colouring)
            return ab

    def _predict_ab_raw(self, gray_small, src=None, cuts=None):
        """gray_small (B,3,S,S) torch -> ab (B,2,S,S) torch. src = full frames (Claude Colorizer finds faces),
        cuts = scene cuts per frame (None = every frame on its own)."""
        if self.kind == "claude":
            return self.ensemble.predict(gray_small, self.device, src)
        if self.kind == "ddcolor_torch":
            return self.tnet.predict(gray_small).to(self.device)
        if self.kind == "deoldify":         # RGB output -> keep only its colour (a/b)
            g = gray_small.float().clamp(0, 1).cpu().numpy()
            parts, i = [], 0
            while i < g.shape[0]:                        # several frames per GPU call when the model allows it
                n = min(self.max_batch, g.shape[0] - i)
                if n > 1 and self.batch_session is not None:
                    try:
                        parts.append(self._run_rgb(g[i:i + n], *self.rgb_mode, sess=self.batch_session))
                        i += n
                        continue
                    except Exception as e:      # noqa  (graphics memory etc.) -> smaller batches from now on
                        self.max_batch = max(1, self.max_batch // 2)
                        if self.max_batch == 1:
                            self.batch_session = None
                        self.log(f"Colorizer: batch failed ({type(e).__name__}) - now {self.max_batch} per call")
                        continue
                parts.append(self._run_rgb(g[i:i + 1], *self.rgb_mode))
                i += 1
            rgb = np.concatenate(parts)
            lab = rgb_to_lab(torch.from_numpy(np.clip(rgb, 0, 1)).to(self.device))
            return lab[:, 1:3]
        if getattr(self, "_bind_ok", None) is not False and str(self.device).startswith("cuda"):
            try:                                   # frames stay on the graphics card (no copies)
                return self._predict_bound(gray_small)
            except Exception as e:      # noqa
                self._bind_ok = False
                self.log(f"Colorizer: direct graphics-card input not possible ({type(e).__name__}) - normal path")
        x = gray_small.float().cpu().numpy().astype(self.np_dtype)
        outs, i = [], 0
        while i < x.shape[0]:
            n = min(self.max_batch, x.shape[0] - i)
            if n > 1 and self.batch_session is not None:
                try:
                    outs.append(self.batch_session.run(None, {self.inp.name: x[i:i + n]})[0])
                    i += n
                    continue
                except Exception as e:      # GPU memory full etc. -> smaller batches from now on
                    self.max_batch = max(1, self.max_batch // 2)
                    if self.max_batch == 1:
                        self.batch_session = None
                    self.log(f"Colorizer: batch failed ({type(e).__name__}) - now {self.max_batch} per call")
                    continue
            rest = x[i:]
            sess = getattr(self, "par_sessions", None) or [self.session]
            outs += _parallel(lambda ss, k: ss.run(None, {self.inp.name: rest[k:k + 1]})[0], sess,
                              list(range(rest.shape[0])))
            break
        out = np.concatenate(outs, 0)
        return torch.from_numpy(out.astype(np.float32)).to(self.device)

    # ------------------------------------------------------------ zero-copy ONNX (IO binding)
    def _bound(self, sess, xt):
        """Run an ONNX session reading xt (CUDA tensor) and writing straight into a CUDA tensor."""
        out = sess.get_outputs()[0]
        tdt = torch.float16 if "float16" in out.type else torch.float32
        ndt = np.float16 if tdt == torch.float16 else np.float32
        key = (id(sess), xt.shape[0])
        shapes = self.__dict__.setdefault("_bind_shapes", {})
        if key not in shapes:                       # first call for this batch size: learn the output shape
            y = sess.run(None, {self.inp.name: xt.cpu().numpy()})[0]
            shapes[key] = tuple(y.shape)
            return torch.from_numpy(np.asarray(y)).to(xt.device)
        y = torch.empty(shapes[key], dtype=tdt, device=xt.device)
        io = sess.io_binding()
        dev = xt.device.index or 0
        io.bind_input(self.inp.name, "cuda", dev, self.np_dtype, tuple(xt.shape), xt.data_ptr())
        io.bind_output(out.name, "cuda", dev, ndt, tuple(y.shape), y.data_ptr())
        torch.cuda.synchronize(xt.device)
        sess.run_with_iobinding(io)
        return y

    def _predict_bound(self, gray_small):
        tdt = torch.float16 if self.np_dtype == np.float16 else torch.float32
        xt = gray_small.to(self.device).to(tdt).contiguous()
        if getattr(self, "_bind_ok", None) is None:       # once: must equal the normal (copying) path
            x = xt[:1]
            ref = torch.from_numpy(np.asarray(self.session.run(None, {self.inp.name: x.cpu().numpy()})[0],
                                              np.float32))
            self._bound(self.session, x)                    # learns the shape
            got = self._bound(self.session, x).float().cpu()
            err = float((got - ref).abs().max() / (ref.abs().max() + 1e-6))
            self._bind_ok = err < 0.01
            self.log(f"  {self.s.model}: frames stay on the graphics card" if self._bind_ok else
                     f"  {self.s.model}: direct graphics-card input differs ({err:.3f}) - normal path")
            if not self._bind_ok:
                raise RuntimeError("differs")
        outs, i = [], 0
        while i < xt.shape[0]:
            n = min(self.max_batch, xt.shape[0] - i)
            if n > 1 and self.batch_session is not None:
                try:
                    outs.append(self._bound(self.batch_session, xt[i:i + n]))
                    i += n
                    continue
                except Exception as e:      # GPU memory full etc. -> smaller batches from now on
                    self.max_batch = max(1, self.max_batch // 2)
                    if self.max_batch == 1:
                        self.batch_session = None
                    self.log(f"Colorizer: batch failed ({type(e).__name__}) - now {self.max_batch} per call")
                    continue
            rest = xt[i:]
            sess = getattr(self, "par_sessions", None) or [self.session]
            outs += _parallel(lambda ss, k: self._bound(ss, rest[k:k + 1]), sess, list(range(rest.shape[0])))
            break
        return torch.cat(outs, 0).float()

    @torch.inference_mode()
    def colorize_batch(self, frames, cuts):
        """frames (B,3,H,W) 0..1 on device; cuts: list[bool] scene cut before each frame.
        Returns colorized (B,3,H,W) 0..1."""
        return self._end(self._begin(frames, cuts))

    def _predict_keys(self, gray, src, cuts=None):
        """Start the colour prediction. Claude Colorizer returns a handle that finishes on the CPU cores in the
        background; if the graphics memory runs out, the batch is predicted in smaller pieces instead."""
        def go(g, f, c):
            if self.kind == "claude":
                return self.ensemble.predict_start(g, self.device, f)
            return self._predict_ab(g, src=f, cuts=c) if c is not None else self._predict_ab(g, src=f)
        n = gray.shape[0]
        try:
            if n <= getattr(self, "_chunk", n):          # (after a memory error: smaller pieces from then on)
                return go(gray, src, cuts)
        except Exception as e:      # noqa
            if not is_oom(e):
                raise
            self._memory_full(n)
        parts, i = [], 0
        while i < n:
            k = max(1, min(self._chunk, n - i))
            try:
                r = go(gray[i:i + k], None if src is None else src[i:i + k],
                       None if cuts is None else cuts[i:i + k])
                parts.append(r.result() if hasattr(r, "result") else r)
                i += k
            except Exception as e2:      # noqa  still full: smaller pieces, down to one frame
                if not is_oom(e2) or k == 1:
                    raise
                self._memory_full()
        return torch.cat(parts, 0)

    def _begin(self, frames, cuts):
        """Part 1 of a batch: colour space, which frames need the colour AI, and START the prediction.
        Nothing here depends on the previous batch being finished, so it can run before it is."""
        b, _, h, w = frames.shape
        lab = rgb_to_lab(frames.float())
        L = lab[:, :1]
        S = self.size
        Ls = F.interpolate(L, size=(S, S), mode="bilinear", align_corners=False)
        ctx = dict(b=b, h=h, w=w, L=L, Ls=Ls, cuts=list(cuts), dec=None, keys=None)
        if self.kind == "claude" and getattr(self, "fast", False):
            dec, keys = None, list(range(b))
            if self.gate is not None:
                small = getattr(self, "_small", None)
                if small is None or len(small) != b:
                    small = acc.small_batch(frames)
                dec = [self.gate.decide(acc.gray_np(small[i]), cuts[i]) for i in range(b)]
                if self.last_ab is None and not getattr(self, "_began", False):
                    dec[0] = acc.COMPUTE
                self._began = True
                keys = [i for i, d in enumerate(dec) if d == acc.COMPUTE]
            ctx.update(dec=dec, keys=keys)
            self._fast_begin(ctx, frames, Ls, cuts, keys)
            return ctx
        if self.gate is None:
            ctx["pred"] = self._predict_keys(gray_rgb_from_L(Ls), frames, cuts)
        else:   # Turbo engine: colour AI only on keyframes; repeated / still frames reuse it
            small = getattr(self, "_small", None)
            if small is None or len(small) != b:
                small = acc.small_batch(frames)
            dec = [self.gate.decide(acc.gray_np(small[i]), cuts[i]) for i in range(b)]
            if self.last_ab is None and not getattr(self, "_began", False):
                dec[0] = acc.COMPUTE         # the very first frame always gets the colour AI
            self._began = True
            keys = [i for i, d in enumerate(dec) if d == acc.COMPUTE]
            ctx.update(dec=dec, keys=keys,
                       pred=self._predict_keys(gray_rgb_from_L(Ls[keys]), frames[keys]) if keys else None)
        return ctx

    # ------------------------------------------------------------ ⚡ Fast mode (Claude Colorizer AI)
    def _fast_begin(self, ctx, frames, Ls, cuts, keys):
        """Which frames get the full Claude Colorizer (key frames) and which only DDColor Tiny; start both."""
        full, light = [], []
        for j, i in enumerate(keys):
            cur = Ls[i:i + 1]
            need = (cuts[i] or self._fast_Ls is None or self._fast_since >= FAST_EVERY
                    or float((cur - self._fast_Ls).abs().mean()) > FAST_MOTION)
            if need:
                full.append(j)
                self._fast_Ls, self._fast_since = cur, 0
            else:
                light.append(j)
                self._fast_since += 1
        gray = gray_rgb_from_L(Ls[keys]) if keys else None
        ctx["fast"] = (full, light)
        ctx["gray_full"] = gray[full] if full else None
        ctx["pred"] = self._predict_keys(gray[full], frames[[keys[j] for j in full]]) if full else None
        ctx["light"] = self._predict_light(gray[light]) if light else None

    def _predict_light(self, gray):
        """DDColor Tiny alone (the fast member of Claude Colorizer AI) -> ab (B,2,S,S)."""
        m = self.ensemble.members[self.ensemble.tiny][0]
        S = gray.shape[-1]

        def go(g):
            if m.size != S:
                g = F.interpolate(g.float(), size=(m.size, m.size), mode="bilinear", align_corners=False)
            ab = m._predict_ab(g).float()
            if ab.shape[-1] != S:
                ab = F.interpolate(ab, size=(S, S), mode="bilinear", align_corners=False)
            return ab
        n, parts, i = gray.shape[0], [], 0
        while i < n:
            k = max(1, min(getattr(self, "_chunk", n), n - i))
            try:
                parts.append(go(gray[i:i + k]))
                i += k
            except Exception as e:      # noqa
                if not is_oom(e) or k == 1:
                    raise
                self._memory_full(k)
        return parts[0] if len(parts) == 1 else torch.cat(parts, 0)

    def _fast_end(self, ctx, Ls):
        """Colours for the COMPUTE frames, in order: key frames = full Claude result; the others = DDColor Tiny,
        shifted toward the last key frame's Claude colours (smooth shift, weaker where the picture moved)."""
        full, light = ctx["fast"]
        keys, handle = ctx["keys"], ctx["pred"]
        P = handle.result() if hasattr(handle, "result") else handle
        tiny_keys = getattr(handle, "tiny", None)
        if full and tiny_keys is None:              # (predicted in pieces after a memory error)
            tiny_keys = self._predict_light(ctx["gray_full"])
        elif tiny_keys is not None and not torch.is_tensor(tiny_keys):
            tiny_keys = torch.from_numpy(np.ascontiguousarray(tiny_keys)).to(self.device)
        fpos = {j: n for n, j in enumerate(full)}
        lpos = {j: n for n, j in enumerate(light)}
        out = []
        for j, i in enumerate(keys):
            if j in fpos:
                n = fpos[j]
                ab = P[n:n + 1]
                self._fk = (ab, tiny_keys[n:n + 1].float(), Ls[i:i + 1])
            else:
                ab = ctx["light"][lpos[j]:lpos[j] + 1]
                if self._fk is not None:
                    abc, abt, Lk = self._fk
                    delta = F.avg_pool2d(abc - abt, 15, stride=1, padding=7, count_include_pad=False)
                    moved = F.avg_pool2d((Ls[i:i + 1] - Lk).abs(), 15, stride=1, padding=7, count_include_pad=False)
                    ab = ab + delta * (0.4 + 0.6 * torch.exp(-moved / 8.0))
            out.append(ab)
        return torch.cat(out, 0) if out else None

    def _end(self, ctx):
        """Part 2: wait for the colours, then reuse, temporal steadiness, full size, profile, correction, style."""
        b, h, w, L, Ls, cuts = ctx["b"], ctx["h"], ctx["w"], ctx["L"], ctx["Ls"], ctx["cuts"]
        pred = ctx["pred"]
        handle = pred
        if "fast" in ctx:
            pred = self._fast_end(ctx, Ls)
        elif hasattr(pred, "result"):
            pred = pred.result()
        if ctx["dec"] is None:
            ab = pred
        else:
            dec, keys, parts = ctx["dec"], ctx["keys"], []
            for i in range(b):
                if dec[i] == acc.COMPUTE:
                    self.last_ab = pred[keys.index(i):keys.index(i) + 1]
                parts.append(self.last_ab)
            ab = torch.cat(parts, 0)
        uns, confs = self._unsure_of(handle, ctx, b)                 # 🎯 how sure the colour models were
        # temporal colour stabilisation (motion-aware EMA on the a/b channels)
        out_ab = []
        k = float(self.s.stability)
        for i in range(b):
            cur = ab[i:i + 1]
            if self.prev_ab is not None and not cuts[i] and k > 0:
                prev_ab, prev_L, ok = self.prev_ab, self.prev_Ls, None
                if getattr(self.s, "follow_motion", True):       # 🏃 move the last colours along with the motion
                    try:
                        from .motion_colour import warp
                        prev_ab, prev_L, ok = warp(self.prev_ab, self.prev_Ls, Ls[i:i + 1])
                    except Exception as e:      # noqa
                        self.log(f"  🏃 follow motion switched off ({type(e).__name__})")
                        self.s.follow_motion = False
                        prev_ab, prev_L, ok = self.prev_ab, self.prev_Ls, None
                motion = (Ls[i:i + 1] - prev_L).abs()                  # lightness change, 0..100
                motion = F.avg_pool2d(motion, 9, stride=1, padding=4)
                keep = k * torch.exp(-motion / 6.0)                    # matching areas keep their colour
                if ok is not None:
                    keep = keep * ok                                   # only where the motion really matches
                if confs[i] is not None:                               # unsure new colour: carry more of the old
                    c = torch.from_numpy(confs[i].astype(np.float32)).to(keep.device)[None, None]
                    if c.shape[-1] != keep.shape[-1]:
                        c = F.interpolate(c, size=keep.shape[-2:], mode="bilinear", align_corners=False)
                    keep = (keep * (1.0 + 0.5 * (1.0 - c))).clamp(max=0.97)
                cur = keep * prev_ab + (1 - keep) * cur
            cur = self._anchor(Ls[i:i + 1], cur, bool(cuts[i]), uns[i])
            cur = self._remember_people(Ls[i:i + 1], cur, bool(cuts[i]))
            self.prev_ab, self.prev_Ls = cur, Ls[i:i + 1]
            out_ab.append(cur)
        ab = torch.cat(out_ab, 0)
        # full size + finishing, in pieces small enough for the graphics memory
        outs, i = [], 0
        f0 = getattr(self, "_fidx", None)        # film frame number of this batch (🎬 per-scene look)
        while i < b:
            n = max(1, min(getattr(self, "_chunk", b), b - i))
            try:
                outs.append(self._finish(L[i:i + n], ab[i:i + n], cuts[i:i + n], h, w,
                                         None if f0 is None else f0 + i))
                i += n
            except Exception as e:      # noqa
                if not is_oom(e) or n == 1:
                    raise
                self._memory_full(n)
        if f0 is not None:
            self._fidx = f0 + b
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

    def _learned_fixes(self):
        """📚 🩺 The colour repairs you KEPT for this colour model are corrected while colouring from now on:
        uncoloured spots -> more learned real colours, patches / blotches -> calmer colour, bleeding -> colour
        follows edges more, faces -> realistic skin counts more, plus red / green / haze / too-strong shadow colour
        toned down in _finish. Strength grows with how often that repair was needed (learn_colour.corrections)."""
        try:
            from .learn_colour import corrections
            fx = corrections(self.s.model)
        except Exception:       # noqa
            fx = {}
        self._fixes = fx
        ens = getattr(self, "ensemble", None)
        if ens is not None and hasattr(ens, "prior"):
            base = getattr(ens, "_fix_base", None)
            if base is None:
                base = ens._fix_base = dict(prior=float(ens.prior), calm=float(ens.calm), edge=float(ens.edge),
                                            skin_w=float(getattr(ens, "skin_w", 0.65)))
            g = fx.get
            ens.prior = min(0.9, base["prior"] + 0.25 * g("grey", 0))
            ens.calm = min(0.6, base["calm"] + 0.15 * max(g("patchy", 0), g("blotch", 0)))
            ens.edge = (base["edge"] * (1 + g("bleed", 0)) if base["edge"] else
                        (1 / 128 if g("bleed", 0) > 0.3 else 0.0))
            ens.skin_w = min(0.95, base["skin_w"] + 0.3 * g("face", 0))
        if fx and getattr(self, "_fix_said", None) != self.s.model:
            from .colour_qc import KINDS
            self._fix_said = self.s.model
            self.log("📚 Learned from the colour repairs you kept: corrected while colouring - " +
                     ", ".join(f"{KINDS.get(k, k)} {v:.0%}" for k, v in sorted(fx.items(), key=lambda x: -x[1])))
        return fx

    def _fix_habits(self, L, ab):
        """📚 🩺 Tone down what this colour model usually needed repairing (red / green casts, green haze, too
        strong colour in dark shadows). ab (B,2,H,W) torch."""
        fx = getattr(self, "_fixes", None) or {}
        if not fx:
            return ab
        a, b = ab[:, 0:1], ab[:, 1:2]
        v = fx.get("red", 0)
        if v:                                            # too reddish: only the strong reds are calmed
            a = a - 0.5 * v * (a - 18.0).clamp(min=0)
        v = fx.get("greenc", 0)
        if v:                                            # too greenish
            a = a + 0.4 * v * (-a - 6.0).clamp(min=0)
        ab = torch.cat([a, b], 1)
        v = fx.get("green", 0)
        if v:                                            # green haze: one more, lighter pass
            from .green_haze import fix_torch
            ab = fix_torch(ab.float(), strength=0.6 * v)
        v = fx.get("shade", 0)
        if v:                                            # colour too strong for its light (deep shadows)
            ab = ab * (1 - 0.4 * v * ((25.0 - L) / 25.0).clamp(0, 1))
        return ab

    def _unsure_of(self, handle, ctx, b):
        """🎯 per frame: how much the colour models disagreed (0..1) and the per-pixel confidence - for the frames
        the Claude Colorizer AI really coloured (frames that reuse colours get None). Also kept for step 10."""
        uns, confs = [None] * b, [None] * b
        u = getattr(handle, "unsure", None)
        if not u:
            return uns, confs
        cf = getattr(handle, "conf", None) or [None] * len(u)
        if ctx.get("dec") is None and "fast" not in ctx:
            idx = list(range(min(b, len(u))))
            pairs = [(i, i) for i in idx]
        else:
            keys = ctx.get("keys") or []
            pairs = [(i, j) for j, i in enumerate(keys) if j < len(u) and i < b]
        rec = getattr(self, "_unsure", None)
        f0 = getattr(self, "_fidx", None)
        for i, j in pairs:
            uns[i] = u[j]
            if ctx.get("dec") is None and "fast" not in ctx:
                confs[i] = cf[j]
            if rec is not None and f0 is not None:
                rec.add(f0 + i, u[j])
        return uns, confs

    def _anchor(self, L, ab, cut, unsure):
        """⚓ the scene follows its surest early frame (only the overall colour at each brightness)."""
        if not getattr(self.s, "scene_anchor", True):
            return ab
        an = getattr(self, "_anchor_obj", None)
        if an is None:
            from .scene_anchor import Anchor
            an = self._anchor_obj = Anchor()
        try:
            out = an.apply(L[0, 0].float().cpu().numpy(), ab[0].float().cpu().numpy(), cut, unsure)
            if out is ab:
                return ab
            return torch.from_numpy(np.ascontiguousarray(out))[None].to(ab.device, ab.dtype)
        except Exception as e:      # noqa
            self.log(f"  ⚓ scene anchor switched off ({type(e).__name__})")
            self.s.scene_anchor = False
            return ab

    def _light(self, L, ab, cuts):
        """💡 night / lamp / daylight colour, followed smoothly through each scene."""
        if not getattr(self.s, "light_aware", True):
            return ab
        try:
            from . import lighting
            tr = getattr(self, "_light_tr", None)
            if tr is None:
                tr = self._light_tr = lighting.Tracker()
            Lm = F.interpolate(L.float(), size=(64, 64), mode="area").cpu().numpy()
            parts = []
            for i in range(ab.shape[0]):
                sc = tr.update(Lm[i, 0], bool(cuts[i]) if i < len(cuts) else False)
                parts.append(lighting.adjust(L[i:i + 1].float(), ab[i:i + 1].float(), sc))
                n = lighting.name(sc)
                if n != getattr(self, "_light_last", "normal") and getattr(self, "_light_n", 0) < 12:
                    if n != "normal":
                        self.log(f"  💡 light: {n}")
                        self._light_n = getattr(self, "_light_n", 0) + 1
                self._light_last = n
            return torch.cat(parts, 0)
        except Exception as e:      # noqa
            self.log(f"  💡 light-aware colour switched off ({type(e).__name__})")
            self.s.light_aware = False
            return ab

    def _remember_people(self, L, ab, cut):
        """👤 the same person keeps the same skin (whole film) and clothing colours (within a scene)."""
        if not getattr(self.s, "remember_people", True):
            return ab
        pm = getattr(self, "_people", False)
        if pm is False:                         # made once, on first use
            from .person_memory import make
            pm = self._people = make(self.log)
        if pm is None:
            return ab
        try:
            out = pm.apply(L[0, 0].float().cpu().numpy(), ab[0].float().cpu().numpy(), cut)
            return torch.from_numpy(out)[None].to(ab.device, ab.dtype)
        except Exception as e:      # noqa
            self.log(f"  👤 person memory switched off ({type(e).__name__})")
            self._people = None
            return ab

    def _scene_palettes(self, L, ab, f0):
        """🎬 per-scene colour references: each frame steered toward ITS scene's palette (frames outside the
        listed scenes: the film-wide Reference Image). Works on ab in place; False when not in use."""
        fn = getattr(self.s, "scene_refs", "")
        fps = getattr(self, "_fps", None)
        if not fn or f0 is None or not fps:
            return False
        try:
            from . import color_profiles as cp
            from . import scene_refs
            base = cp.load(self.s.profile) if self.s.profile else None
            table = scene_refs.load(fn, base)
        except Exception as e:      # noqa - a missing / damaged file: colorize as before
            if not getattr(self, "_sr_warned", False):
                self.log(f"Per-scene colour references not used ({type(e).__name__}).")
                self._sr_warned = True
            self.s.scene_refs = ""
            return False
        from .color_profiles import apply as apply_profile
        strength = float(self.s.profile_strength or 0.8)
        t0 = float(getattr(self.s, "time_offset", 0) or 0)
        pals = [scene_refs.palette_at(table, t0 + (f0 + k) / fps) for k in range(L.shape[0])]
        k = 0
        while k < len(pals):                  # runs of frames with the same palette, one call each
            j = k
            while j + 1 < len(pals) and pals[j + 1] is pals[k]:
                j += 1
            p = pals[k] if pals[k] is not None else (self.s.profile or None)
            if p:
                ab[k:j + 1] = apply_profile(L[k:j + 1], ab[k:j + 1], p, strength)
            k = j + 1
        return True

    def _scene_grade(self, f0, n):
        """🎬 per-scene look: (saturation, warmth) per frame as (n,1,1,1) tensors, or None."""
        tw = getattr(self.s, "scene_tweaks", None)
        fps = getattr(self, "_fps", None)
        if not tw or f0 is None or not fps:
            return None
        sat, warm, hit = [], [], False
        for k in range(n):
            t = float(getattr(self.s, "time_offset", 0) or 0) + (f0 + k) / fps
            dw, sm = 0.0, 1.0
            for a, b_, w_, s_ in tw:
                if a <= t < b_:
                    dw, sm, hit = float(w_), float(s_), True
                    break
            sat.append(float(self.s.saturation) * sm)
            warm.append(float(self.s.warmth) + dw)
        if not hit:
            return None
        mk = lambda v: torch.tensor(v, device=self.device, dtype=torch.float32).view(n, 1, 1, 1)
        return mk(sat), mk(warm)

    def _memory_full(self, n=None):
        """Graphics memory ran out: free the extra model copies (parallel / batch copies - of the Claude
        Colorizer's members too), give the memory back and continue with half as many frames at a time."""
        freed = 0
        engines = [self] + [m for m, _ in getattr(getattr(self, "ensemble", None), "members", None) or []]
        for eng in engines:
            if len(getattr(eng, "par_sessions", None) or []) > 1:
                freed += len(eng.par_sessions) - 1
                eng.par_sessions = []
            if getattr(eng, "batch_session", None) is not None:
                freed += 1
                eng.batch_session, eng.max_batch = None, 1
        release_gpu()
        n = n or getattr(self, "_chunk", 8)
        self._chunk = max(1, min(getattr(self, "_chunk", n), n) // 2)
        self.log(f"  graphics memory full - now {self._chunk} frame(s) at a time"
                 + (f", {freed} extra model cop{'ies' if freed != 1 else 'y'} freed" if freed else ""))

    def _finish(self, L, ab, cuts, h, w, f0=None):
        ab = F.interpolate(ab, size=(h, w), mode="bicubic", align_corners=False).clamp(-127, 127)
        if not self._scene_palettes(L, ab, f0) and self.s.profile:   # steer toward the reference palette
            from .color_profiles import apply as apply_profile
            ab = apply_profile(L, ab, self.s.profile, float(self.s.profile_strength))
        if self.autocolor is not None:   # ✓ automatic colour correction (measured small, steady over time)
            ab = self._autocorrect(L, ab, cuts)
        if getattr(self.s, "green_fix", True):          # 🟢 no murky green haze on skin, clothing, walls
            from .green_haze import fix_torch
            ab = fix_torch(ab.float())
        ab = self._fix_habits(L.float(), ab)            # 📚 🩺 what the repairs you kept taught it
        ab = self._light(L, ab, cuts)                    # 💡 night looks like night, candles glow warm
        per = self._scene_grade(f0, L.shape[0])
        if per is not None:
            L2, ab = grade(L, ab, self.s.style, per[0], per[1])
        else:
            L2, ab = grade(L, ab, self.s.style, float(self.s.saturation), float(self.s.warmth))
        if getattr(self, "_era", None):                 # 🎞 the colour of the film stock of its decade
            from .era import grade as era_grade
            L2, ab = era_grade(L2, ab, self._era, ERA_STRENGTH)
        return lab_to_rgb(torch.cat([L2, ab], 1))

    def _autocorrect(self, L, ab, cuts):
        from .autocolor import correct_torch
        Lm = F.interpolate(L.float(), size=(64, 64), mode="area")
        abm = F.interpolate(ab.float(), size=(64, 64), mode="area")
        Ln, abn = Lm.cpu().numpy(), abm.cpu().numpy()
        parts = []
        for i in range(ab.shape[0]):
            ca, cb, g = self.autocolor.update(Ln[i, 0], abn[i, 0], abn[i, 1], cut=bool(cuts[i]))
            parts.append(correct_torch(L[i:i + 1].float(), ab[i:i + 1].float(), ca, cb, g, self.autocolor.warm))
        return torch.cat(parts, 0)

    def reset(self):
        self.prev_ab = self.prev_Ls = None
        for k in ("_anchor_obj", "_light_tr"):          # ⚓ 💡 start fresh
            o = getattr(self, k, None)
            if o is not None:
                o.reset()
        self.last_ab = None
        self._began = False               # the next frame is a "first frame" again (always coloured)
        self._fk = self._fast_Ls = None   # ⚡ Fast mode: last key frame (colours) / its picture
        self._fast_since = 0
        if getattr(self, "autocolor", None) is not None:
            self.autocolor.reset()
        if self.gate is not None:
            self.gate.reset()

    # ------------------------------------------------------------ video
    def _segment(self, info, start, count, out_path, encoder, bitrate, done_before, total, t0):
        W, H = info.width - info.width % 2, info.height - info.height % 2
        crop = getattr(self, "_crop", None)
        if crop and any(crop):              # ⬛ the colour AI works on the picture only; bars added back as black
            t, b, l, r = crop
            cw, ch = info.width - l - r, info.height - t - b
            cw, ch = cw - cw % 2, ch - ch % 2
            writer = fio.AsyncWriter(out_path, cw, ch, info.fps_str, encoder, bitrate, pad=(W, H, l, t))
            reader = fio.FrameReader(info, start, count, size=(cw, ch), crop=crop)
            W, H = cw, ch
        else:
            writer = fio.AsyncWriter(out_path, W, H, info.fps_str, encoder, bitrate)   # encodes in background
            reader = fio.FrameReader(info, start, count)
        self._fidx, self._fps = start, float(getattr(info, "fps", 0) or 0) or 24.0   # 🎬 film time of each frame
        detector = SceneCutDetector()
        live = LiveFeed(self.progress)
        self.gate = acc.FrameGate(self.s.speed)
        self.reset()
        bs = max(4, self.max_batch)          # read as many frames as one GPU call can take
        if self.kind == "claude" and W * H > 2_500_000:      # 4K: full frames take a lot of graphics memory
            bs = max(4, bs // 2)
        self._chunk = bs                     # made smaller automatically if the graphics memory runs out
        rq, errors = queue.Queue(maxsize=3), []

        clock = {"read": 0.0, "write": 0.0}       # ⏱ where the time goes (the slowest stage sets the speed)
        seg_t0 = time.time()

        def read_worker():
            try:
                while not self.stop.is_set():
                    b = reader.read(bs)
                    rq.put(b)
                    if b is None:
                        return
            except Exception as e:  # noqa
                errors.append(e)
                rq.put(None)
        threading.Thread(target=read_worker, daemon=True).start()
        written = 0
        # ⚡ overlap (Claude Colorizer AI): batch N+1 goes through the graphics card while the CPU cores are
        # still combining batch N - both are busy at the same time. Frames are still written in order.
        overlap = self.kind == "claude"
        pending = None

        def flush(p):
            nonlocal written
            ctx, batch = p
            y = self._end(ctx)[:, :, :H, :W]
            out = (y.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            pins = getattr(self, "_pins", None)
            if pins is not None:                        # 📍 your colour pins (colour_pins.py)
                try:
                    out = pins.apply(out, start + written)
                except Exception as e:      # noqa
                    self.log(f"📍 colour pins switched off for this video ({type(e).__name__}: {e})")
                    self._pins = None
            tw = time.time()
            writer.write(out)
            clock["write"] += time.time() - tw
            live(lambda: batch[0], lambda: out[0], frame=start + written)
            written += out.shape[0]
            el = time.time() - t0
            fps = (done_before + written - self._resume) / max(el, 1e-3)
            self.progress(stage="Colorizing", fraction=(done_before + written) / max(total, 1), fps=fps,
                          eta=(total - done_before - written) / max(fps, 1e-3),
                          frame=done_before + written, total=total)
        try:
            while True:
                if self.stop.is_set():
                    raise Cancelled()
                tr = time.time()
                try:
                    batch = rq.get(timeout=0.5)
                except queue.Empty:
                    clock["read"] += time.time() - tr
                    continue
                clock["read"] += time.time() - tr
                if errors:
                    raise errors[0]
                if batch is None:
                    break
                from .gpu_upload import upload             # ⚡ pinned-memory copy to the graphics card
                x = upload(np.ascontiguousarray(batch), self.device).permute(0, 3, 1, 2).float() / 255.0
                if self.s.force_gray:
                    x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
                self._small = acc.small_batch(x)        # one GPU->CPU copy per batch
                cuts = [detector.is_cut_small(self._small[i]) for i in range(x.shape[0])]
                ctx = self._begin(x, cuts)
                del x
                if not overlap:
                    flush((ctx, batch))
                    continue
                if pending is not None:
                    flush(pending)
                pending = (ctx, batch)
            if pending is not None:
                flush(pending)
                pending = None
            writer.close()
            if self.gate.report():
                self.log(self.gate.report())
            from .stage_time import report as stage_report
            line = stage_report(time.time() - seg_t0, clock["read"], clock["write"])
            if line:
                self.log(line)
            pm = getattr(self, "_people", None)
            if pm:                                       # 👤 actors seen often -> remembered for the next films
                try:
                    from .person_memory import save_library
                    save_library(pm.people, self.log)
                except Exception as e:      # noqa
                    self.log(f"  👤 actor library not saved ({type(e).__name__})")
        except BaseException:
            writer.abort()
            raise
        finally:
            reader.close()
            self.gate = None
        return written

    def convert(self, input_path, output_path):
        """HDR10 output is switched on only while the FINAL file is written (never for temp files)."""
        try:
            return self._convert(input_path, output_path)
        finally:
            fio.HDR_OUT = 0

    def _set_era(self, input_path, info=None):
        from .era import ERAS, resolve
        self._era = resolve(getattr(self.s, "era", ""), input_path, info)
        ens = getattr(self, "ensemble", None)
        self._learned_fixes()                           # 📚 🩺 what the repairs you kept taught it
        if ens is not None and hasattr(ens, "new_film"):    # 🧱 a new film: object colour memory starts empty
            try:
                ens.new_film()
            except Exception:       # noqa
                pass
        if ens is not None and getattr(ens, "learned", None) is not None:      # 🎞 the film's decade, learned
            try:
                from .web_learn import with_era
                base = getattr(ens, "_base_learned", None) or ens.learned
                ens._base_learned = base
                ens.learned = with_era(base, self._era, self.log) if self._era else base
            except Exception as e:      # noqa
                self.log(f"  🎞 decade knowledge not used ({type(e).__name__})")
        if self._era:
            self.log(f"🎞 Film era: {self._era} - {ERAS[self._era]['note']}")
        return self._era

    def _convert(self, input_path, output_path):
        s = self.s
        from .auto_reference import ensure_for_job
        ensure_for_job(s, input_path, self.log)     # ⚡ reference profile for each new black & white video
        info = fio.probe(input_path)
        self._set_era(input_path, info)
        self._crop = fio.letterbox(info, self.log) if getattr(s, "skip_bars", True) else None   # ⬛ bars skipped
        self._learn_t0, self._learn_info = time.time(), info
        try:                                            # 📍 colour pins of this video
            from .colour_pins import tracker_for
            self._pins = tracker_for(s, input_path, info, self._crop, self.log)
        except Exception:       # noqa
            self._pins = None
        try:                                            # 📚 this model's films often needed flicker / drift repairs
            from .learn_colour import stability_boost
            boost = stability_boost(s.model)
            if boost and not getattr(self, "_boosted", False):
                s.stability = min(0.95, float(s.stability) + boost)
                self._boosted = True
                self.log(f"📚 Learned from earlier films: {s.model} gets +{boost:.2f} colour stability "
                         f"(now {s.stability:.2f}) - fewer colour repairs needed afterwards.")
        except Exception:       # noqa
            pass
        self.log(f"Colorizing {os.path.basename(input_path)}  {info.width}x{info.height} "
                 f"@ {float(info.fps):.3f} fps, {info.frames} frames")
        encoder = fio.pick_encoder(s.encoder, info.width, self.hw.encoders)
        bitrate, audio_mode = fio.plan_size(info, s.target_size_gb, MIN_SIZE_GB, MAX_SIZE_GB)
        if s.bitrate_override:
            bitrate, audio_mode = s.bitrate_override, "copy"
        self.log(f"Encoder {encoder}, target {min(max(s.target_size_gb, MIN_SIZE_GB), MAX_SIZE_GB):.1f} GB "
                 f"({bitrate / 1e6:.1f} Mbps)")
        safe = "".join(c if c.isalnum() or c in " ._-()" else "_"
                       for c in os.path.splitext(os.path.basename(output_path))[0]).strip()
        parts_dir = os.path.join(FOLDERS["temp"], "color_" + (safe or "job"))
        os.makedirs(parts_dir, exist_ok=True)
        _same_settings_or_restart(parts_dir, s, input_path, self.log)   # ♻ resumed blocks only with the same look
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        seg = max(1, int(round(s.segment_seconds * float(info.fps))))
        segments = [(st, min(seg, info.frames - st)) for st in range(0, info.frames, seg)]
        files, done, t0, self._resume = [], 0, time.time(), 0
        if getattr(s, "hdr", 0) and not info.hdr and not s.bitrate_override:
            fio.HDR_OUT = int(s.hdr)          # 🌈 the colorized film is written as HDR10
            self.log(f"SDR → HDR10 output, peak {int(s.hdr)} nits (inverse tone mapping).")
        for k, (st, cnt) in enumerate(segments):
            part = os.path.join(parts_dir, f"part_{k:04d}.mp4")
            files.append(part)
            if os.path.exists(part + ".done") and os.path.exists(part):
                done += cnt
                self._resume, t0 = done, time.time()
                continue
            n = None if k == len(segments) - 1 else cnt
            from .uncertain import Recorder
            self._unsure = Recorder(float(info.fps) or 24.0)       # 🎯 how sure the colour AI was, per second
            done += self._segment(info, st, n, part, encoder, bitrate, done, info.frames, t0)
            self._unsure.save_part(part)
            self._unsure = None
            open(part + ".done", "w").close()
        self.log("Muxing audio, subtitles and chapters...")
        self.progress(stage="Finishing", fraction=1.0)
        fio.mux_final(files, info, output_path, s.output_format, os.path.join(parts_dir, "list.txt"),
                      audio_mode, stereo=False)
        if not float(getattr(s, "time_offset", 0) or 0) and not s.bitrate_override:
            try:                                        # 🎯 the unsure scenes are shown first in step 10
                from .uncertain import finish as unsure_finish
                unsure_finish(files, output_path, self.log)
            except Exception:       # noqa
                pass
        from .diskspace import remove_job_files     # 🧹 finished: colorized blocks are not needed any more
        remove_job_files(parts_dir, log=self.log)
        self.log(f"Colorized: {output_path} ({os.path.getsize(output_path) / 1024 ** 3:.2f} GB)")
        try:                                            # 📚 this PC's real speed, for the next expected time
            el = time.time() - self._learn_t0
            if el > 30 and not self._resume and not s.bitrate_override:
                from .learn_colour import remember_speed
                remember_speed(s.model, getattr(self, "fast", False), info.height, info.frames / el)
        except Exception:       # noqa
            pass
        return output_path

    @torch.inference_mode()
    def preview_styles(self, input_path, seconds, max_w=1280):
        """One AI pass, then every style -> (original, {style: image}) as uint8 arrays."""
        info = fio.probe(input_path)
        self._set_era(input_path, info)
        f = fio.read_frame_at(info, seconds)
        if f is None:
            raise RuntimeError("Could not read a frame at that time")
        step = max(1, int(np.ceil(f.shape[1] / max_w)))
        f = np.ascontiguousarray(f[::step, ::step])
        x = torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if self.s.force_gray:
            x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        L = rgb_to_lab(x)[:, :1]
        Ls = F.interpolate(L, size=(self.size, self.size), mode="bilinear", align_corners=False)
        ab = self._predict_ab(gray_rgb_from_L(Ls), src=x)      # one AI pass (gallery = single frame)
        ab = F.interpolate(ab, size=L.shape[-2:], mode="bicubic", align_corners=False).clamp(-127, 127)
        if self.autocolor is not None:            # show the automatic colour correction too
            ab = self._autocorrect(L, ab, [True])
        to_np = lambda t: (t[0].clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        out = {}
        for name in STYLES:                       # the 8 styles on their own
            L2, ab2 = grade(L, ab, name, float(self.s.saturation), float(self.s.warmth))
            out[name] = to_np(lab_to_rgb(torch.cat([L2, ab2], 1)))
        from .color_profiles import REF_PROFILE, PROFILE_PREFIX, apply as apply_profile, list_profiles
        strength = float(self.s.profile_strength) or 0.8
        for p in list_profiles():                 # option 9 "Reference Image" + any other profiles
            abp = apply_profile(L, ab, p, strength)
            L2, ab2 = grade(L, abp, DEFAULT_STYLE, float(self.s.saturation), float(self.s.warmth))
            key = REF_PROFILE if p == REF_PROFILE else PROFILE_PREFIX + p
            out[key] = to_np(lab_to_rgb(torch.cat([L2, ab2], 1)))
        return to_np(x), out

    @torch.inference_mode()
    def preview_corrections(self, input_path, seconds, examples, max_w=960):
        """One AI pass, then every colour-correction example (preset, intensity) with your style ->
        (original, uncorrected, [image per example]) as uint8 arrays."""
        from .autocolor import AutoColor
        from .colorfix import autocolor_params
        info = fio.probe(input_path)
        self._set_era(input_path, info)
        f = fio.read_frame_at(info, seconds)
        if f is None:
            raise RuntimeError("Could not read a frame at that time")
        step = max(1, int(np.ceil(f.shape[1] / max_w)))
        f = np.ascontiguousarray(f[::step, ::step])
        x = torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if self.s.force_gray:
            x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        L = rgb_to_lab(x)[:, :1]
        Ls = F.interpolate(L, size=(self.size, self.size), mode="bilinear", align_corners=False)
        ab = self._predict_ab(gray_rgb_from_L(Ls), src=x)
        ab = F.interpolate(ab, size=L.shape[-2:], mode="bicubic", align_corners=False).clamp(-127, 127)
        if self.s.profile:
            from .color_profiles import apply as apply_profile
            ab = apply_profile(L, ab, self.s.profile, float(self.s.profile_strength))
        to_np = lambda t: (t[0].clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()

        def finish(ab2):
            L2, ab3 = grade(L, ab2, self.s.style, float(self.s.saturation), float(self.s.warmth))
            return to_np(lab_to_rgb(torch.cat([L2, ab3], 1)))
        keep = self.autocolor
        out = []
        try:
            for preset, intensity in examples:
                params = autocolor_params(preset, intensity)
                self.autocolor = AutoColor(params) if params else None
                out.append(finish(self._autocorrect(L, ab, [True]) if self.autocolor is not None else ab))
        finally:
            self.autocolor = keep
        return to_np(x), finish(ab), out

    def preview(self, input_path, seconds):
        info = fio.probe(input_path)
        self._set_era(input_path, info)
        f = fio.read_frame_at(info, seconds)
        if f is None:
            raise RuntimeError("Could not read a frame at that time")
        x = torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if self.s.force_gray:
            x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        self.reset()
        y = self.colorize_batch(x, [True])
        to_np = lambda t: (t[0].clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return to_np(x), to_np(y)
