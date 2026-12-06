# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""ONNX Runtime ↔ CUDA: make the GPU version find its CUDA libraries, and detect a version mismatch.

onnxruntime-gpu 1.27 and newer are built for CUDA 13 (cublas64_13.dll …); 1.22-1.26 for CUDA 12.
PyTorch for this program uses CUDA 12, so ONNX Runtime must be 1.22-1.26 (1.21 on Windows was built
against CUDA 11 by mistake). The CUDA / cuDNN DLLs that come with PyTorch are used by ONNX Runtime too."""
import importlib.metadata as md
import os
import sys

CUDA12_SPEC = "onnxruntime-gpu>=1.22,<1.27"
CUDA13_SPEC = "onnxruntime-gpu>=1.27"
_DONE = False


def _ver(pkg):
    try:
        return md.version(pkg)
    except Exception:
        return None


def _vt(v):
    try:
        return tuple(int(x) for x in v.split("+")[0].split(".")[:2])
    except Exception:
        return (0, 0)


def torch_cuda_major():
    """Major CUDA version of the installed PyTorch (from its version tag, without importing torch)."""
    v = _ver("torch") or ""
    if "+cu" in v:
        tag = v.split("+cu")[1]
        return int(tag[:2]) if tag[:2].isdigit() else None
    return None


def mismatch():
    """-> pip spec that fixes ONNX Runtime, or None when it fits PyTorch's CUDA."""
    ort = _ver("onnxruntime-gpu")
    if not ort:
        return None
    cuda = torch_cuda_major()
    if cuda == 12 and (_vt(ort) >= (1, 27) or _vt(ort) <= (1, 21)):
        return CUDA12_SPEC
    if cuda is not None and cuda >= 13 and _vt(ort) < (1, 27):
        return CUDA13_SPEC
    return None


def prepare():
    """Call before creating an ONNX Runtime session: load PyTorch first (it brings the CUDA / cuDNN
    DLLs) and let ONNX Runtime use them."""
    global _DONE
    if _DONE:
        return
    _DONE = True
    lib = None
    try:
        import torch
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.name == "nt" and os.path.isdir(lib):
            os.add_dll_directory(lib)
            os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass
    try:
        import onnxruntime as ort
        try:
            ort.set_default_logger_severity(3)       # errors only - no TensorRT build warnings in the log
        except Exception:
            pass
        if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
            # torch already loaded CUDA / cuDNN - then nothing to preload (and no "Skip loading" notes)
            if "torch" not in sys.modules:
                try:
                    ort.preload_dlls(directory=lib or "")
                except TypeError:
                    ort.preload_dlls()
    except Exception:
        pass


def repair(log=print):
    """Install the ONNX Runtime that matches PyTorch's CUDA (used at start-up and by Self-test)."""
    import subprocess
    import sys
    spec = mismatch()
    if not spec:
        return False
    log(f"Fixing ONNX Runtime: onnxruntime-gpu {_ver('onnxruntime-gpu')} does not match PyTorch's CUDA "
        f"{torch_cuda_major()} → installing {spec}…")
    py = sys.executable
    if py.lower().endswith("pythonw.exe"):
        py = py[:-11] + "python.exe"
    from .pipenv import pip_env
    from .pipenv import constraint_args
    r = subprocess.run([py, "-m", "pip", "install", spec, *constraint_args(), "--disable-pip-version-check"], env=pip_env(), capture_output=True,
                       text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout)[-400:])
    log("ONNX Runtime fixed: " + str(_ver("onnxruntime-gpu")))
    return True
