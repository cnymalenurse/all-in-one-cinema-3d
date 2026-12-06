# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""GPU auto-detection and per-vendor tuning (NVIDIA CUDA, AMD DirectML/ROCm, CPU)."""
import subprocess
import sys
from dataclasses import dataclass

import torch

from .config import MODEL_BALANCED as MODEL_BASE
from .config import MODEL_BEST as MODEL_LARGE
from .config import MODEL_FAST as MODEL_SMALL


@dataclass
class HardwareProfile:
    vendor: str          # nvidia | amd | intel | cpu
    backend: str         # cuda | rocm | directml | cpu
    name: str
    vram_gb: float
    device: object
    fp16: bool
    batch_size: int
    model: str           # key of DEPTH_MODELS
    depth_resolution: int
    encoders: tuple      # preferred hardware encoders, best first
    vram_total_gb: float = 0.0   # what the card has (vram_gb = what the AI tools plan with)

    def describe(self):
        tot = self.vram_total_gb or self.vram_gb
        vram = f" {tot:.0f} GB" if tot else ""
        return f"{self.name}{vram} · {self.backend.upper()}"


def _windows_gpus():
    """Return [(name, vram_gb)] from Windows (works even without a GPU torch build)."""
    if sys.platform != "win32":
        return []
    try:
        ps = ("Get-CimInstance Win32_VideoController | "
              "ForEach-Object { $_.Name + '|' + $_.AdapterRAM }")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                             text=True, timeout=15, creationflags=0x08000000).stdout
        res = []
        for line in out.splitlines():
            if "|" in line:
                n, r = line.rsplit("|", 1)
                try:
                    gb = int(r) / 1024 ** 3   # AdapterRAM caps at 4 GB, only a hint
                except ValueError:
                    gb = 0
                res.append((n.strip(), gb))
        return res
    except Exception:
        return []


def _tier(vram_gb, vendor):
    """Pick batch / model / depth resolution for the amount of VRAM."""
    if vram_gb >= 20:
        t = (8, MODEL_LARGE, 518)
    elif vram_gb >= 14:
        t = (8, MODEL_LARGE, 518)
    elif vram_gb >= 10:
        t = (6, MODEL_BASE, 518)
    elif vram_gb >= 7.5:
        t = (4, MODEL_BASE, 518)
    elif vram_gb >= 5.5:
        t = (2, MODEL_BASE, 518)
    else:
        t = (1, MODEL_SMALL, 392)
    if vendor == "amd":   # DirectML has more overhead per op; keep batches modest
        t = (max(1, min(t[0], 4)), t[1], t[2])
    return t


def vram_budget(total_gb, name=""):
    """Graphics memory the AI tools plan with: the card minus what Windows and the screen need
    (1 GB on laptops - the card also drives the built-in display -, 0.6 GB on desktops, 0.5 GB on small cards)."""
    if total_gb <= 0:
        return 0.0
    laptop = any(k in (name or "").lower() for k in ("laptop", "mobile", "max-q"))
    reserve = 1.0 if laptop else 0.6
    if total_gb <= 6:
        reserve = min(reserve, 0.5)
    return round(max(0.5, total_gb - reserve), 2)


def _cuda_profile():
    props = torch.cuda.get_device_properties(0)
    name = props.name.replace("NVIDIA ", "").replace("GeForce ", "")
    total = props.total_memory / 1024 ** 3
    vram = vram_budget(total, name)          # 🖥 a little is left for Windows and the screen
    is_rocm = getattr(torch.version, "hip", None) is not None
    vendor = "amd" if is_rocm else "nvidia"
    batch, model, res = _tier(vram, "nvidia")
    enc_pref = None
    try:                                     # ⚡ what "Test & tune this PC" measured here (when it was run)
        from .pc_tune import adjust
        batch, model, res, enc_pref = adjust(batch, model, res, ("hevc_nvenc", "h264_nvenc", "av1_nvenc"), name,
                                             total)
    except Exception:
        pass
    if vendor == "nvidia":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        encoders = tuple(e for e in (enc_pref or ()) if e in ("hevc_nvenc", "h264_nvenc")) or ("hevc_nvenc", "h264_nvenc")
    else:
        encoders = ("hevc_amf", "h264_amf")
    return HardwareProfile(vendor, "rocm" if is_rocm else "cuda", name, vram,
                           torch.device("cuda"), True, batch, model, res, encoders, total)


def _directml_profile():
    import torch_directml  # noqa
    dev = torch_directml.device()
    name = torch_directml.device_name(0) if hasattr(torch_directml, "device_name") else "DirectML GPU"
    vendor = "amd" if any(k in name.upper() for k in ("AMD", "RADEON")) else \
             "intel" if "INTEL" in name.upper() else "nvidia" if "NVIDIA" in name.upper() else "amd"
    vram = 0.0
    for n, gb in _windows_gpus():
        if n.upper()[:12] in name.upper() or name.upper()[:12] in n.upper():
            vram = gb
    # AdapterRAM may be capped at 4 GB. Never guess a larger budget.
    if vram <= 0:
        vram = 0.0
    batch, model, res = _tier(vram, vendor)
    encoders = {"amd": ("hevc_amf", "h264_amf"), "intel": ("hevc_qsv", "h264_qsv"),
                "nvidia": ("hevc_nvenc", "h264_nvenc")}[vendor]
    return HardwareProfile(vendor, "directml", name, vram, dev, True, batch, model, res, encoders)


def _cpu_profile():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    vendor_enc = ()
    for n, _ in _windows_gpus():
        u = n.upper()
        if "NVIDIA" in u:
            vendor_enc = ("hevc_nvenc", "h264_nvenc")
        elif "AMD" in u or "RADEON" in u:
            vendor_enc = vendor_enc or ("hevc_amf", "h264_amf")
        elif "INTEL" in u:
            vendor_enc = vendor_enc or ("hevc_qsv", "h264_qsv")
    return HardwareProfile("cpu", "cpu", "CPU", 0.0, torch.device("cpu"), False, 1,
                           MODEL_SMALL, 392, vendor_enc)


_CACHE = {}


def detect(choice="auto"):
    """choice: auto | cuda | directml | cpu"""
    if choice in _CACHE:
        return _CACHE[choice]
    prof = None
    if choice in ("auto", "cuda") and torch.cuda.is_available():
        prof = _cuda_profile()
    if prof is None and choice in ("auto", "directml"):
        try:
            prof = _directml_profile()
        except Exception:
            prof = None
    if prof is None:
        prof = _cpu_profile()
    _CACHE[choice] = prof
    return prof


def vendor_hint():
    """Cheap check used by the installer: nvidia | amd | intel | none."""
    names = " ".join(n.upper() for n, _ in _windows_gpus())
    if "NVIDIA" in names:
        return "nvidia"
    if "AMD" in names or "RADEON" in names:
        return "amd"
    if "INTEL" in names and "ARC" in names:
        return "intel"
    return "none"
