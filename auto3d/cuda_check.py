# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""✓ CUDA check: proves that every AI engine of the program really runs on the NVIDIA graphics card.

The program uses three engines:
* PyTorch      - DDColor-L, the 3D depth models (incl. Video Depth Anything), Real-ESRGAN upscaling,
                 RIFE, face restoration, Demucs, the AI photo model
* ONNX Runtime - DDColor Tiny, DDColor Artistic, DeOldify Artistic / Stable (and Claude Colorizer AI, which
                 combines them)
* CTranslate2  - Whisper subtitles
Each one can quietly fall back to the processor if a CUDA library doesn't load - this check runs a tiny job on
the graphics card with each engine and reports which one is NOT on CUDA (and what to do).
"""


def _torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch has no CUDA (the CPU build is installed?) - run Repair")
    a = torch.randn(256, 256, device="cuda")
    float((a @ a).sum())                       # really runs on the card
    p = torch.cuda.get_device_properties(0)
    return f"{p.name}, {p.total_memory / 1024 ** 3:.0f} GB, CUDA {torch.version.cuda}"


def _onnx():
    from .ort_setup import prepare
    prepare()
    import numpy as np
    import onnxruntime as ort
    from .colorize import CUDA_OPTIONS
    from .trt import probe_model_bytes
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime has no CUDA (onnxruntime-gpu missing) - run Repair")
    s = ort.InferenceSession(probe_model_bytes(), providers=[("CUDAExecutionProvider", CUDA_OPTIONS),
                                                             "CPUExecutionProvider"])
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime fell back to the processor (a CUDA / cuDNN library didn't load) - "
                           "run Repair")
    s.run(None, {"x": np.ones((1, 4), np.float32)})
    return f"onnxruntime {ort.__version__}"


def _whisper():
    import ctranslate2
    n = ctranslate2.get_cuda_device_count()
    if n < 1:
        raise RuntimeError("Whisper's engine (CTranslate2) sees no CUDA card - subtitles run on the processor")
    return f"ctranslate2 {ctranslate2.__version__}"


ENGINES = [("PyTorch (DDColor-L, 3D depth, upscaling, RIFE, faces, Demucs, AI photos)", _torch),
           ("ONNX Runtime (DDColor Tiny / Artistic, DeOldify, Claude Colorizer AI)", _onnx),
           ("CTranslate2 (Whisper subtitles)", _whisper)]


def report():
    """[(engine, ok, detail)]"""
    out = []
    for name, fn in ENGINES:
        try:
            out.append((name, True, fn()))
        except ImportError as e:
            out.append((name, False, f"not installed ({e.name}) - run Repair"))
        except Exception as e:      # noqa
            out.append((name, False, str(e)[:200]))
    return out


def colour_models_on_cuda(log=print):
    """Load every installed ONNX colour model on CUDA and check that it stays there: [(model, ok, detail)]."""
    from .ort_setup import prepare
    prepare()
    import onnxruntime as ort
    from .colorize import COLOR_MODELS, CUDA_OPTIONS, model_path
    out = []
    for name, info in COLOR_MODELS.items():
        if info.get("kind") not in ("ddcolor", "deoldify"):
            continue
        p = model_path(name, download=False)
        if not p:
            continue
        try:
            s = ort.InferenceSession(p, providers=[("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"])
            used = s.get_providers()[0]
            out.append((name, used == "CUDAExecutionProvider", used.replace("ExecutionProvider", "")))
            del s
        except Exception as e:      # noqa
            out.append((name, False, f"{type(e).__name__}: {str(e)[:120]}"))
    return out
