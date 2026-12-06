import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile


def data_dirs():
    appdata = os.environ.get("APPDATA") or os.path.expanduser(r"~\AppData\Roaming")
    root = os.path.join(appdata, "AI Video Colorizer")
    learned = os.path.join(appdata, "AI Video Colorizer Learning")
    os.makedirs(root, exist_ok=True)
    os.makedirs(learned, exist_ok=True)
    return root, learned


def _memory():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("available_phys", ctypes.c_ulonglong),
                        ("commit_limit", ctypes.c_ulonglong), ("commit_available", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                        ("extended_virtual", ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (status.total_phys / 1024 ** 3, status.commit_limit / 1024 ** 3,
                    status.commit_available / 1024 ** 3)
        return None, None, None
    try:
        import psutil
        ram, swap = psutil.virtual_memory(), psutil.swap_memory()
        return ram.total / 1024 ** 3, (ram.total + swap.total) / 1024 ** 3, (ram.available + swap.free) / 1024 ** 3
    except (ImportError, OSError):
        return None, None, None


def _gpu():
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            return props.name, props.total_memory / 1024 ** 3
    except (ImportError, RuntimeError, OSError):
        pass
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.run(
                [executable, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode == 0:
                name, memory = result.stdout.splitlines()[0].rsplit(",", 1)
                return name.strip(), float(memory.strip()) / 1024
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    if os.name == "nt":
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "(Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name)"],
                capture_output=True, text=True, timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().splitlines()[0], None
        except (OSError, subprocess.SubprocessError):
            pass
    return "Unknown", None


def recommend(ram_gb, commit_gb, vram_gb, cores):
    """Conservative defaults; missing measurements never imply high-end hardware."""
    limited = (ram_gb is None or ram_gb < 12 or commit_gb is None or commit_gb < 12
               or vram_gb is None or vram_gb < 6)
    threads = max(1, min(12, max(1, (cores or 1) - 2)))
    if ram_gb is None or ram_gb < 8 or commit_gb is None or commit_gb < 8:
        threads = min(threads, 4)
    workers = 2 if (ram_gb is not None and ram_gb >= 24 and commit_gb is not None
                    and commit_gb >= 24 and vram_gb is not None and vram_gb >= 7.5) else 1
    return {"tier": "conservative" if limited else "balanced",
            "cpu_threads": threads, "recommended_workers": workers,
            "recommended_scale": 0.75 if ram_gb is None or ram_gb < 8 else 1.0,
            "recommended_quality": "Balanced", "batch_size": 1 if limited else 2,
            "upscale": "HD 720p" if limited else "Full HD 1080p",
            "audio_method": "classic" if limited else "ai"}


def scan_hardware(force=False, profile_path=None, install_dir=None):
    install_dir = install_dir or os.path.dirname(os.path.abspath(__file__))
    if profile_path is None:
        root, _ = data_dirs()
        key = hashlib.sha256(os.path.normcase(os.path.abspath(install_dir)).encode("utf-8")).hexdigest()[:12]
        profile_path = os.path.join(root, "safe_hardware_profile_" + key + ".json")
    marker = os.path.join(install_dir, ".aivc-install-id")
    if not os.path.isfile(marker):
        marker = os.path.join(os.path.dirname(install_dir), ".aivc-install-id")
    try:
        with open(marker, encoding="ascii") as f:
            install_id = f.read().strip()
    except FileNotFoundError:
        install_id = "unmanaged:" + os.path.normcase(os.path.abspath(install_dir))
    if not force:
        try:
            with open(profile_path, encoding="utf-8") as f:
                profile = json.load(f)
            if profile.get("version") == 2 and profile.get("install_id") == install_id:
                profile["_cached"] = True
                return profile
        except FileNotFoundError:
            pass
    ram, commit, available_commit = _memory()
    gpu, vram = _gpu()
    try:
        free = shutil.disk_usage(install_dir).free / 1024 ** 3
    except OSError:
        free = None
    cores = os.cpu_count() or 1
    profile = {"version": 2, "install_id": install_id, "os": platform.platform(),
               "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "Unknown"),
               "cores": cores, "ram_gb": round(ram, 1) if ram is not None else None,
               "gpu": gpu, "vram_gb": round(vram, 1) if vram is not None else None,
               "commit_limit_gb": round(commit, 1) if commit is not None else None,
               "commit_available_gb": round(available_commit, 1) if available_commit is not None else None,
               "disk_free_gb": round(free, 1) if free is not None else None,
               "disk_path": os.path.abspath(install_dir), "ffmpeg": shutil.which("ffmpeg") or "",
               **recommend(ram, commit, vram, cores)}
    os.makedirs(os.path.dirname(os.path.abspath(profile_path)), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".hardware-", suffix=".tmp",
                                     dir=os.path.dirname(os.path.abspath(profile_path)))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2)
        os.replace(temporary, profile_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return profile
