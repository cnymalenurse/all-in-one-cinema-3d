# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚡ Test & tune this PC (version 1.3.7) - runs by itself at the first start (and again when the graphics card,
memory or processor change), measures what THIS PC really does, and sets the program up to work best with it.

Measured (about 1-3 minutes, never while a job runs):
  • 🎮 graphics memory - the size AND how much the AI can really use (tested in safe steps, given back at once);
  • 🎮 graphics card speed (half and full precision maths);
  • 🧊 the depth models you have: pictures per second at the program's depth size;
  • 🎞 every video encoder that works here (graphics card and processor) - frames per second at 1080p;
  • 🧠 the processor: how fast it reads (decodes) video;
  • 💾 memory (RAM) and 🪟 Windows' virtual memory (page file size, and whether it is set up safely);
  • 💽 the temporary-files drive: write and read speed, free space.
Then (saved in settings/pc_tuning.json and used every time the program starts):
  • "Auto (best for my GPU)" uses the best depth model that is fast enough here, with batch sizes that fit the memory
    that is really usable;
  • the fastest working video encoder is tried first;
  • memory buffers follow the free RAM; warnings for a slow / nearly full drive and for virtual memory, with
    🛠 Fix it for me for the virtual memory.
Each job still fine-tunes its own batch size and remembers it (Turbo engine) - this gives it a good start."""
import json
import os
import tempfile
import time

from .config import FOLDERS

VERSION = 1
TARGET_FPS = {"large": 4.0, "base": 6.0}       # depth pictures per second needed to use the bigger models


def _file():
    return os.path.join(FOLDERS["settings"], "pc_tuning.json")


def load():
    try:
        with open(_file(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("version") == VERSION else {}
    except Exception:       # noqa
        return {}


def save(d):
    os.makedirs(os.path.dirname(_file()), exist_ok=True)
    with open(_file() + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(_file() + ".tmp", _file())


def fingerprint():
    """What the tuning depends on - when it changes (new graphics card, more memory…) the PC is tested again."""
    try:
        from .sysprofile import get
        p = get()
        return f"{p.gpu}|{round(p.vram_total)}|{round(p.ram_total)}|{p.cores}"
    except Exception:       # noqa
        return "unknown"


def needed():
    d = load()
    return not d or d.get("fingerprint") != fingerprint()


# ------------------------------------------------------------------ measuring
def measure_vram(step_mb=256, keep_free_mb=600):
    """(total GB, really usable GB) - allocates in safe steps up to what the card gives, then frees it all."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0, 0.0
        free, total = torch.cuda.mem_get_info()
        blocks, got = [], 0
        limit = max(0, free - keep_free_mb * 1024 ** 2)
        try:
            while got + step_mb * 1024 ** 2 <= limit:
                blocks.append(torch.empty(step_mb * 1024 ** 2, dtype=torch.uint8, device="cuda"))
                got += step_mb * 1024 ** 2
        except RuntimeError:
            pass
        finally:
            del blocks
            torch.cuda.empty_cache()
        return round(total / 1024 ** 3, 1), round(got / 1024 ** 3, 1)
    except Exception:       # noqa
        return 0.0, 0.0


def measure_gpu_speed(n=2048, reps=10):
    """TFLOPS (half precision, full precision) of the graphics card - 0 when there is none."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0, 0.0
        out = []
        for dt in (torch.float16, torch.float32):
            a = torch.randn(n, n, device="cuda", dtype=dt)
            b = torch.randn(n, n, device="cuda", dtype=dt)
            (a @ b).sum().item()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                c = a @ b
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            out.append(round(2 * n ** 3 * reps / dt_s / 1e12, 1))
            del a, b, c
        torch.cuda.empty_cache()
        return tuple(out)
    except Exception:       # noqa
        return 0.0, 0.0


def measure_depth(n=6, log=print, stop=None):
    """{model name: pictures per second} for the depth models that are downloaded."""
    from .config import MODEL_INFO
    from .updater import local_revision, test_picture, _depth_of
    out = {}
    img = test_picture()
    for name, info in MODEL_INFO.items():
        if stop is not None and stop.is_set():
            break
        repo = info.get("repo")
        if not repo or info.get("files") or not local_revision(repo):
            continue
        try:
            _depth_of(repo, img)                          # (first run loads the model)
            t0 = time.perf_counter()
            for _ in range(n):
                _depth_of(repo, img)
            out[name] = round(n / (time.perf_counter() - t0), 2)
            log(f"  🧊 {name}: {out[name]} pictures per second")
        except Exception as e:      # noqa
            log(f"  🧊 {name}: not measured ({type(e).__name__})")
    return out


def measure_encoders(seconds=3, log=print, stop=None):
    """{encoder: frames per second at 1080p} for every encoder that works here."""
    from . import ffmpeg_io as fio
    out = {}
    for enc in ("hevc_nvenc", "av1_nvenc", "h264_nvenc", "hevc_amf", "av1_amf", "h264_amf", "hevc_qsv",
                "av1_qsv", "h264_qsv", "libx265", "libx264", "libsvtav1"):
        if stop is not None and stop.is_set():
            break
        if not fio.encoder_works(enc):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            o = os.path.join(tmp, "e.mkv")
            t0 = time.perf_counter()
            r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-f", "lavfi", "-i",
                         f"testsrc2=s=1920x1080:r=24:d={seconds}", "-c:v", enc] +
                        (["-preset", "veryfast"] if enc in ("libx265", "libx264") else []) +
                        (["-preset", "10"] if enc == "libsvtav1" else []) + [o])
            if r.returncode == 0:
                out[enc] = round(24 * seconds / (time.perf_counter() - t0), 1)
                log(f"  🎞 {enc}: {out[enc]} fps")
    return out


def measure_decode(seconds=4):
    """How fast the processor reads 1080p H.264 video (frames per second)."""
    from . import ffmpeg_io as fio
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "d.mp4")
        fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-f", "lavfi", "-i",
                 f"testsrc2=s=1920x1080:r=24:d={seconds}", "-c:v", "libx264", "-preset", "ultrafast", src])
        t0 = time.perf_counter()
        r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-threads", "0", "-i", src, "-f", "null", "-"])
        if r.returncode != 0:
            return 0.0
        return round(24 * seconds / (time.perf_counter() - t0), 1)


def measure_disk(folder=None, mb=256):
    """(write MB/s, read MB/s, free GB) of the temporary-files drive."""
    import shutil
    folder = folder or FOLDERS["temp"]
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, "_disk_speed_test.bin")
    block = os.urandom(4 * 1024 ** 2)
    try:
        t0 = time.perf_counter()
        with open(p, "wb", buffering=0) as f:
            for _ in range(mb // 4):
                f.write(block)
            os.fsync(f.fileno())
        w = mb / max(time.perf_counter() - t0, 1e-6)
        t0 = time.perf_counter()
        with open(p, "rb", buffering=0) as f:
            while f.read(4 * 1024 ** 2):
                pass
        r = mb / max(time.perf_counter() - t0, 1e-6)
    finally:
        try:
            os.remove(p)
        except OSError:
            pass
    return round(w), round(r), round(shutil.disk_usage(folder).free / 1024 ** 3, 1)


def measure_memory():
    """dict(ram_total, ram_free, page_file, commit_free, virtual_ok, virtual_why) - RAM and virtual memory."""
    from .sysprofile import get
    p = get(refresh=True)
    out = dict(ram_total=p.ram_total, page_file=p.page_file, ram_free=None, commit_free=None, virtual_ok=True,
               virtual_why="")
    try:
        from .safety_guard import read_commit, read_ram
        out["ram_free"] = read_ram()
        c = read_commit()
        if c:
            out["commit_free"] = round(c[0], 1)
    except Exception:       # noqa
        pass
    try:
        from . import pagefile
        problem, text = pagefile.assess(pagefile.read_config(), p.ram_total)
        out["virtual_ok"], out["virtual_why"], out["virtual_problem"] = problem is None, text, problem
    except Exception:       # noqa
        pass
    return out


# ------------------------------------------------------------------ deciding
def _standard_models():
    from .config import MODEL_BALANCED, MODEL_BEST, MODEL_FAST
    return {MODEL_FAST: "small", MODEL_BALANCED: "base", MODEL_BEST: "large"}


def decide(m, tiers=None):
    """The tuning from the measurements (pure - also used by the tests)."""
    from .config import MODEL_INFO
    t = {}
    usable = m.get("vram_usable") or 0.0
    if usable:
        from .hardware import _tier
        b, model, res = _tier(usable + 0.6, m.get("vendor", "nvidia"))   # (usable + what Windows keeps)
        t.update(batch=b, model=model, res=res)
    fps = m.get("depth_fps") or {}
    # only the three standard 3D models - never a special one (metric / indoor / outdoor) that only shares a size
    by_size = {size: (name, fps[name]) for name, size in _standard_models().items() if name in fps}
    if "large" in by_size and by_size["large"][1] >= TARGET_FPS["large"] and usable >= 7:
        t["model"] = by_size["large"][0]
    elif "base" in by_size and by_size["base"][1] >= TARGET_FPS["base"]:
        t["model"] = by_size["base"][0]
    elif by_size.get("small"):
        if not ("base" in by_size and by_size["base"][1] >= TARGET_FPS["base"] * 0.6):
            t["model"] = by_size["small"][0]
    if t.get("model") and t["model"] not in MODEL_INFO:
        t.pop("model")
    enc = m.get("encoders") or {}
    hw = sorted([e for e in enc if e.endswith(("_nvenc", "_amf", "_qsv"))], key=lambda e: -enc[e])
    hevc_first = sorted([e for e in hw if e.startswith("hevc")], key=lambda e: -enc[e])
    t["encoders"] = hevc_first + [e for e in hw if e not in hevc_first] + \
        [e for e in ("libx265", "libx264") if e in enc]
    ram_free = m.get("ram_free") or m.get("ram_total") or 0
    t["queue_depth"] = 8 if ram_free >= 24 else 6 if ram_free >= 12 else 4 if ram_free >= 6 else 2
    notes = []
    if m.get("disk_write") is not None and m["disk_write"] < 150:
        notes.append(f"💽 The temporary-files drive writes only {m['disk_write']} MB/s - an SSD makes every job "
                     "faster (Settings → folders).")
    if m.get("disk_free") is not None and m["disk_free"] < 60:
        notes.append(f"💽 Only {m['disk_free']:.0f} GB free on the temporary-files drive - a movie needs about 3x "
                     "its size while it is made.")
    if not m.get("virtual_ok", True):
        notes.append("🪟 Windows' virtual memory is not set up safely" + (f" ({m['virtual_why']})" if
                                                                          m.get("virtual_why") else "") +
                     " - press 🛠 Fix it for me.")
    if usable and m.get("vram_total") and usable < m["vram_total"] * 0.6:
        notes.append(f"🎮 Only {usable:.1f} of {m['vram_total']:.0f} GB graphics memory was free - other programs "
                     "(browsers, games, recorders) use the rest; close them for big jobs.")
    if not usable and not m.get("encoders", {}).keys() & {"hevc_nvenc", "hevc_amf", "hevc_qsv"}:
        notes.append("🎮 No supported graphics card was found - the AI runs on the processor (very slow).")
    t["notes"] = notes
    return t


def run(log=print, stop=None, busy=None):
    """The whole test -> dict(measured, tuning). Saved for later starts. Raises InterruptedError when stopped."""
    def check():
        if (stop is not None and stop.is_set()) or (busy and busy()):
            raise InterruptedError
    m = {}
    log("⚡ Testing this PC - about 1-3 minutes…")
    try:
        from .hardware import detect
        hw = detect()
        m["vendor"], m["gpu"] = hw.vendor, hw.name
    except Exception:       # noqa
        m["vendor"], m["gpu"] = "cpu", ""
    check()
    m["vram_total"], m["vram_usable"] = measure_vram()
    log(f"  🎮 graphics memory: {m['vram_total']} GB, {m['vram_usable']} GB really usable for the AI")
    check()
    m["tflops_fp16"], m["tflops_fp32"] = measure_gpu_speed()
    if m["tflops_fp16"]:
        log(f"  🎮 graphics card speed: {m['tflops_fp16']} TFLOPS (half), {m['tflops_fp32']} TFLOPS (full)")
    check()
    m.update(measure_memory())
    log(f"  💾 memory: {m['ram_total']} GB RAM" + (f", {m['ram_free']:.1f} GB free" if m.get('ram_free') else "")
        + f" · 🪟 virtual memory: page file {m['page_file']} GB" + ("" if m["virtual_ok"] else " ⚠ not safe"))
    check()
    m["disk_write"], m["disk_read"], m["disk_free"] = measure_disk()
    log(f"  💽 temporary-files drive: write {m['disk_write']} MB/s, read {m['disk_read']} MB/s, "
        f"{m['disk_free']} GB free")
    check()
    m["decode_fps"] = measure_decode()
    log(f"  🧠 processor reads 1080p video at {m['decode_fps']} fps")
    check()
    m["encoders"] = measure_encoders(log=log, stop=stop)
    check()
    m["depth_fps"] = measure_depth(log=log, stop=stop)
    t = decide(m)
    d = dict(version=VERSION, fingerprint=fingerprint(), when=time.strftime("%Y-%m-%d %H:%M"), measured=m,
             tuning=t)
    save(d)
    _APPLIED.clear()
    log("⚡ Tuned for this PC: " + summary(d))
    return d


def summary(d=None):
    d = d or load()
    t = d.get("tuning") or {}
    bits = []
    if t.get("model"):
        bits.append(f"depth model {t['model']}")
    if t.get("batch"):
        bits.append(f"batch {t['batch']}")
    if t.get("encoders"):
        bits.append(f"encoder {t['encoders'][0]}")
    if t.get("queue_depth"):
        bits.append(f"{t['queue_depth']} frames buffered")
    return ", ".join(bits) or "standard settings"


# ------------------------------------------------------------------ using it
_APPLIED = {}


def tuning(gpu=None, vram=None):
    """The saved tuning - only for the same graphics card (and its memory) it was measured on."""
    key = (gpu, None if vram is None else round(vram))
    if _APPLIED.get("key") != key:
        d = load()
        m = d.get("measured") or {}
        same = d and (gpu is None or (m.get("gpu") == gpu and (vram is None or round(m.get("vram_total") or 0) ==
                                                                round(vram))))
        t = dict(d.get("tuning") or {}) if same else {}
        if t.get("model") and t["model"] not in _standard_models():
            try:                                 # (saved by 1.6.8 and older: re-decided from the saved measurements)
                fixed = decide(m).get("model")
            except Exception:       # noqa
                fixed = None
            if fixed:
                t["model"] = fixed
            else:
                t.pop("model")
        _APPLIED.update(key=key, t=t)
    return _APPLIED["t"]


def adjust(batch, model, res, encoders, gpu=None, vram=None):
    """hardware.py: the tier's choices, replaced by what was measured on this PC (when it was measured)."""
    t = tuning(gpu, vram)
    if not t:
        return batch, model, res, encoders
    enc = tuple(e for e in t.get("encoders", []) if e in encoders) + tuple(e for e in encoders
                                                                          if e not in t.get("encoders", []))
    return t.get("batch", batch), t.get("model", model), t.get("res", res), enc or encoders
