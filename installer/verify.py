"""Post-install self-test. Exit code 0 = everything needed to convert movies works."""
import os
import sys

# The installer saves this output to a file: on Windows that is the old "charmap" code page, which cannot
# write emoji (model names like "🤖 Claude Colorizer AI") - always write UTF-8 instead.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
problems = []


def check(name, fn):
    try:
        info = fn()
        print(f"[OK]   {name}" + (f" - {info}" if info else ""), flush=True)
    except Exception as e:
        print(f"[FAIL] {name} - {e}", flush=True)
        problems.append(name)


def _torch():
    import torch
    x = torch.rand(2, 2) @ torch.rand(2, 2)
    return f"torch {torch.__version__}, CUDA {'yes' if torch.cuda.is_available() else 'no'}"


def _gpu():
    from auto3d import hardware
    p = hardware.detect()
    import torch
    x = torch.rand(1, 3, 64, 64, device=p.device)
    import torch.nn.functional as F
    F.grid_sample(x, torch.zeros(1, 8, 8, 2, device=p.device), align_corners=True)
    return p.describe()


def _libs():
    import customtkinter, transformers, PIL, numpy, huggingface_hub, cv2  # noqa
    missing = []
    for mod in ("onnx",):                        # batched colorizer
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        raise RuntimeError("missing: " + ", ".join(missing) + " (run Repair from the Start menu)")
    try:
        import tkinterdnd2  # noqa
    except Exception:
        return f"transformers {transformers.__version__} (drag & drop unavailable)"
    return f"transformers {transformers.__version__}"


def _ffmpeg():
    from auto3d import ffmpeg_io as f
    r = f.run([f.ffmpeg_bin(), "-hide_banner", "-version"])
    if r.returncode:
        raise RuntimeError("ffmpeg does not start")
    encs = [e for e in ("hevc_nvenc", "h264_nvenc", "hevc_amf", "hevc_qsv", "libx265", "libx264")
            if f.encoder_works(e)]
    if not encs:
        raise RuntimeError("no working video encoder")
    return "encoders: " + ", ".join(encs)


def _model():
    from auto3d.config import DEPTH_MODELS
    from auto3d.model_manager import is_downloaded
    have = [n for n in DEPTH_MODELS if is_downloaded(n)]
    if not have:
        raise RuntimeError("no depth model downloaded yet (will download on first use)")
    return f"{len(have)} of {len(DEPTH_MODELS)} downloaded: " + ", ".join(have)


def _ort():
    from auto3d.ort_setup import mismatch, prepare
    fix = mismatch()
    if fix:
        raise RuntimeError(f"ONNX Runtime does not match PyTorch's CUDA - run Repair (installs {fix})")
    prepare()                    # CUDA / cuDNN DLLs from PyTorch (no 'cublas64_xx.dll not found' noise)
    import onnxruntime as ort
    prov = [p.replace("ExecutionProvider", "") for p in ort.get_available_providers()]
    return f"onnxruntime {ort.__version__} ({', '.join(prov)})"


def _color_model():
    from auto3d.colorize import COLOR_MODELS, is_downloaded
    have = [n for n in COLOR_MODELS if is_downloaded(n)]
    if not have:
        raise RuntimeError("not downloaded yet (will download on first use)")
    return ", ".join(have)


check("PyTorch", _torch)
check("Graphics card", _gpu)
check("Libraries", _libs)
check("ffmpeg", _ffmpeg)
check("Depth models", _model)
check("Colorizer (ONNX Runtime)", _ort)
check("Colorization model", _color_model)


def _cuda_engines():
    """Every AI engine really runs on the NVIDIA card (skipped on other graphics cards)."""
    from auto3d import hardware
    if hardware.detect().vendor != "nvidia":
        return "no NVIDIA card - CUDA not used"
    from auto3d.cuda_check import report
    bad = [f"{n.split(' (')[0]}: {d}" for n, ok, d in report() if not ok]
    if bad:
        raise RuntimeError("NOT on CUDA - " + " | ".join(bad))
    return "PyTorch, ONNX Runtime and Whisper all run on CUDA"


def _cuda_colour():
    from auto3d import hardware
    if hardware.detect().vendor != "nvidia":
        return "no NVIDIA card"
    from auto3d.cuda_check import colour_models_on_cuda
    res = colour_models_on_cuda()
    bad = [f"{n} ({d})" for n, ok, d in res if not ok]
    if bad:
        raise RuntimeError("not on CUDA: " + ", ".join(bad))
    return f"{len(res)} colour model(s) load on CUDA"


check("CUDA - every AI engine", _cuda_engines)
check("CUDA - colour models", _cuda_colour)


def _restore_models():
    from auto3d.restore import models_ready
    if not models_ready():
        raise RuntimeError("not downloaded yet (will download on first use)")
    return "Real-ESRGAN general, weak-denoise and AnimeVideo v3"


check("Restore / upscale models", _restore_models)


def _rife():
    from auto3d.rife import is_downloaded
    if not is_downloaded():
        raise RuntimeError("not downloaded yet (will download on first use)")
    return "RIFE AI frame interpolation ready"


check("RIFE frame interpolation", _rife)


def _faces():
    from auto3d.facerestore import is_downloaded
    import cv2  # noqa: F401
    if not is_downloaded():
        raise RuntimeError("face models not downloaded yet (will download on first use)")
    return "GFPGAN v1.4 + YuNet face detector"


check("Face restoration", _faces)


def _fps_keep():
    """Encode 10 frames at 23.976 fps and confirm the exact rate survives the pipeline."""
    import tempfile
    import numpy as np
    from auto3d import ffmpeg_io as f
    out = os.path.join(tempfile.gettempdir(), "ca3d_fps_test.mkv")
    w = f.FrameWriter(out, 64, 64, "24000/1001", "libx264", 1_000_000)
    w.write(np.zeros((10, 64, 64, 3), np.uint8))
    w.close()
    info = f.probe(out)
    os.remove(out)
    if info.fps_str != "24000/1001":
        raise RuntimeError(f"frame rate changed to {info.fps_str}")
    return "original frame rate kept (23.976 = 24000/1001)"


check("Frame rate preserved", _fps_keep)
critical = [p for p in problems if p not in ("Depth models", "Colorization model", "Restore / upscale models")]
sys.exit(1 if critical else 0)
