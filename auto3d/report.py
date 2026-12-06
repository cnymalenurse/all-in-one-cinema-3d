# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🧾 One-click problem report: one .zip with everything needed to find and fix a problem.

Contents: the last session logs, the latest self-test report, system information (Windows, GPU, driver,
memory, disk), versions of Python / PyTorch / ONNX Runtime / FFmpeg and the other packages, the program
settings and the list of downloaded models.
Privacy: API keys and tokens (Hugging Face hf_… and similar) are never included - they live in Windows
Credential Manager - and anything that looks like a key, the Windows user name and e-mail addresses are
replaced by placeholders. No video, picture or sound is included. Nothing is sent anywhere: the file
is saved on the Desktop for you to share."""
import glob
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile

from .config import APP_NAME, FOLDERS

PACKAGES = ("torch", "torchvision", "onnxruntime", "onnxruntime-gpu", "onnxruntime-directml", "onnx",
            "customtkinter", "numpy", "opencv-python-headless", "transformers", "huggingface_hub", "diffusers",
            "einops", "demucs", "faster-whisper", "ctranslate2", "Pillow")
_SECRET = [re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), re.compile(r"hf_[A-Za-z0-9]{16,}"),
           re.compile(r"(?i)(api[_-]?key|token|password|secret)(\"?\s*[:=]\s*\"?)[^\"\s,}]{6,}"),
           re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")]


def scrub(text):
    """Remove keys, tokens, e-mail addresses and the Windows user name."""
    for i, rx in enumerate(_SECRET):
        if i == 2:
            text = rx.sub(lambda m: m.group(1) + m.group(2) + "<removed>", text)
        elif i == 3:
            text = rx.sub("<e-mail>", text)
        else:
            text = rx.sub("<removed>", text)
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        text = re.sub(re.escape(user), "<user>", text, flags=re.IGNORECASE)
    return text


def _cmd(args, timeout=20):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return (r.stdout or r.stderr).strip()
    except Exception as e:      # noqa
        return f"({type(e).__name__})"


def _memory_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 1024 ** 3
    except Exception:
        return 0.0


def system_info(app=None):
    lines = [f"{APP_NAME} problem report - {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"OS: {platform.platform()}  Python {sys.version.split()[0]} ({sys.executable})"]
    mem = _memory_gb()
    if mem:
        lines.append(f"Memory: {mem:.0f} GB")
    hw = getattr(app, "hw_profile", None) if app is not None else None
    if hw is not None:
        lines.append(f"GPU (program): {hw.describe()} · batch {hw.batch_size} · model {hw.model}")
    lines.append("nvidia-smi: " + _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                                        "--format=csv,noheader"]))
    try:
        import torch
        lines.append(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, "
                     f"CUDA {getattr(torch.version, 'cuda', None)}")
    except Exception as e:      # noqa
        lines.append(f"PyTorch: not importable ({type(e).__name__}: {e})")
    try:
        import onnxruntime as ort
        lines.append(f"ONNX Runtime {ort.__version__}: {ort.get_available_providers()}")
    except Exception as e:      # noqa
        lines.append(f"ONNX Runtime: not importable ({type(e).__name__})")
    try:
        from .ffmpeg_io import ffmpeg_bin
        lines.append("FFmpeg: " + _cmd([ffmpeg_bin(), "-version"]).splitlines()[0])
    except Exception as e:      # noqa
        lines.append(f"FFmpeg: ({type(e).__name__})")
    for root in {os.path.splitdrive(FOLDERS["models"])[0] + os.sep, FOLDERS["models"]}:
        try:
            u = shutil.disk_usage(root if os.path.exists(root) else os.getcwd())
            lines.append(f"Disk {root}: {u.free / 1024 ** 3:.0f} GB free of {u.total / 1024 ** 3:.0f} GB")
        except Exception:
            pass
    lines.append("")
    lines.append("Packages:")
    for p in PACKAGES:
        try:
            lines.append(f"  {p} {md.version(p)}")
        except Exception:
            pass
    return "\n".join(lines)


def model_list():
    out = []
    for p in sorted(glob.glob(os.path.join(FOLDERS["models"], "**", "*"), recursive=True)):
        if os.path.isfile(p) and os.path.getsize(p) > 1_000_000:
            out.append(f"{os.path.relpath(p, FOLDERS['models'])}  {os.path.getsize(p) / 1024 ** 2:.0f} MB")
    return "\n".join(out) or "(no models downloaded)"


def make(app=None, dest_dir=None, n_logs=5):
    """-> path of the report .zip (saved on the Desktop)."""
    if dest_dir is None:
        desk = os.path.join(os.path.expanduser("~"), "Desktop")
        dest_dir = desk if os.path.isdir(desk) else FOLDERS["logs"]
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, time.strftime("AllInOneCinema3DDeluxe-report-%Y%m%d-%H%M%S.zip"))
    logs = sorted(glob.glob(os.path.join(FOLDERS["logs"], "session_*.log")), key=os.path.getmtime)[-n_logs:]
    tests = sorted(glob.glob(os.path.join(FOLDERS["logs"], "selftest-*.txt")), key=os.path.getmtime)[-1:]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("system.txt", scrub(system_info(app)))
        z.writestr("models.txt", scrub(model_list()))
        for f in logs + tests:
            try:
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    z.writestr("logs/" + os.path.basename(f), scrub(fh.read()[-2_000_000:]))
            except OSError:
                pass
        try:
            from .gui import SETTINGS_FILE
            with open(SETTINGS_FILE, "r", encoding="utf-8") as fh:
                z.writestr("settings.json", scrub(fh.read()))
        except Exception:
            pass
        if app is not None:
            try:
                z.writestr("open_videos.json", scrub(json.dumps(_open_videos(app), indent=1)))
            except Exception:
                pass
    return path


def _open_videos(app):
    """Which tab has which videos and statuses (file names only, no content)."""
    out = {"3d": [(os.path.basename(r.path), _status(r)) for r in getattr(app, "rows", [])]}
    for k, p in (getattr(app, "pages", {}) or {}).items():
        if hasattr(p, "rows"):
            out[k] = [(os.path.basename(r.path), _status(r)) for r in p.rows]
    return out


def _status(r):
    try:
        return r.status.cget("text")
    except Exception:
        return ""
