# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🛠 Try the fix - the one-click fix for the common reasons a job fails (shown next to each error in the ✕ Errors
tab of the job-complete window, and used by 🩺 Before you start):
  • the drive is full            -> 🧹 free up space (temporary files) / choose another drive;
  • graphics memory ran out      -> 🛟 safe memory mode (smaller batches, less in the graphics memory), try again;
  • Windows' virtual memory      -> 🧠 the virtual-memory fix;
  • a file is locked / no access -> 📂 open the folder (close the player using it) / choose another save folder;
  • the video file is damaged    -> ▶ play it to check;
  • the video encoder failed     -> 🖥 encode on the processor from now on;
  • the graphics driver is old   -> 🌐 the NVIDIA driver page;
  • a part of the program is missing -> 🛠 repair the program;
  • no internet for a download   -> 🔁 try again.
Each fix also offers 🔁 Try again when the tab can simply be started again."""
import os
import webbrowser

KINDS = [   # (kind, words in the error / its plain-English reason) - the most specific first
    ("disk", ("no space left", "disk full", "errno 28", "not enough space", "hard drive is full")),
    ("gpu_memory", ("out of memory", "outofmemory", "graphics-card memory", "failed to allocate", "887a0005",
                    "e_outofmemory")),
    ("virtual_memory", ("virtual memory", "page file", "paging file", "commit")),
    ("access", ("permission denied", "access is denied", "errno 13", "winerror 5", "blocked access",
                "being used by another process", "winerror 32")),
    ("component", ("component is missing", "no module named", "dll load failed", "ffmpeg is missing")),
    ("encoder", ("video encoder failed", "nvenc", "openencodesessionex", "no capable devices", "amf", "encoder")),
    ("driver", ("nvidia driver", "driver is too old", "driver version is insufficient", "cudnn", "cublas")),
    ("damaged", ("damaged", "invalid data found", "moov atom", "corrupt", "error while decoding")),
    ("network", ("internet", "connection", "timed out", "download")),
]

LABELS = {"disk": "🧹 Free up space", "gpu_memory": "🛟 Safe memory mode", "virtual_memory": "🧠 Fix virtual memory",
          "access": "📂 Open the folder", "damaged": "▶ Play the file to check it",
          "encoder": "🖥 Encode on the processor", "driver": "🌐 Get the newest NVIDIA driver",
          "component": "🛠 Repair the program", "network": "🔁 Try again"}


def classify(text):
    low = str(text or "").lower()
    for kind, words in KINDS:
        if any(w in low for w in words):
            return kind
    return None


def label(kind):
    return LABELS.get(kind)


# ------------------------------------------------------------------ the fixes
def safe_memory(app=None, on=True):
    """🛟 Smaller batches and less kept in the graphics memory (sysprofile) - also after a restart."""
    try:
        from . import sysprofile
        sysprofile.SAFE = bool(on)
        p = sysprofile.get()
        if on and hasattr(p, "vram_budget"):
            p.vram_budget = max(1.5, float(p.vram_budget) * 0.6)
        if on and hasattr(p, "queue_depth"):
            p.queue_depth = max(1, int(p.queue_depth) // 2)
    except Exception:       # noqa
        pass
    if app is not None:
        try:
            app.settings_extra["safe_memory"] = bool(on)
            app._save_settings()
        except Exception:       # noqa
            pass
    return True


def cpu_encoder(app=None, on=True):
    """🖥 The processor encodes the video from now on (the graphics card's encoder failed)."""
    from . import ffmpeg_io as fio
    fio.FORCE_CPU_ENCODER = bool(on)
    if app is not None:
        try:
            app.settings_extra["cpu_encoder"] = bool(on)
            app._save_settings()
        except Exception:       # noqa
            pass
    return True


def _open(p):
    try:
        os.startfile(p)         # noqa
        return True
    except Exception:       # noqa
        return False


def run(kind, app=None, video="", retry=None):
    """Do the fix. -> a short text saying what was done (and what to do next)."""
    if kind == "disk":
        try:
            if app is not None and hasattr(app, "_clear_temp"):
                app._clear_temp()
                return "🧹 Temporary files cleared - press 🔁 Try again (or save to a drive with more space)."
        except Exception:       # noqa
            pass
        return "Free some space on the drive (or choose another 'Save to' drive), then try again."
    if kind == "gpu_memory":
        safe_memory(app)
        return "🛟 Safe memory mode is on - the job uses less graphics memory now. Close games / other AI programs " \
               "and press 🔁 Try again."
    if kind == "virtual_memory":
        try:
            app._check_virtual_memory(force=True)
        except Exception:       # noqa
            pass
        return "🧠 The virtual-memory window shows what to do."
    if kind == "access":
        if video:
            _open(os.path.dirname(video) or ".")
        return "📂 Close any player or program that has the file open, or choose another 'Save to' folder - then " \
               "try again."
    if kind == "damaged":
        if video and os.path.exists(video):
            _open(video)
        return "▶ If the video does not play to the end either, the file itself is damaged - re-download / re-rip it."
    if kind == "encoder":
        cpu_encoder(app)
        return "🖥 The processor encodes from now on (a little slower, always works) - press 🔁 Try again."
    if kind == "driver":
        try:
            webbrowser.open("https://www.nvidia.com/Download/index.aspx")
        except Exception:       # noqa
            pass
        return "🌐 Install the newest Game Ready / Studio driver, restart the PC, then try again."
    if kind == "component":
        try:
            from .__main__ import run_repair
            run_repair(["(found by the error check)"])
        except Exception:       # noqa
            pass
        return "🛠 The repair installs the missing parts - start the job again afterwards."
    if kind == "network" and retry:
        retry()
        return "🔁 Started again."
    return "Press 🔁 Try again."
