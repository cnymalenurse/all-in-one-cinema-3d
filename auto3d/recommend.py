# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⭐ Recommended Settings - one gold button on every tab.

1. The PC is scanned once: graphics card (name, video memory, NVIDIA/AMD/Intel), system memory, processor
   cores and the free space on the drive used for temporary files.
2. Every tab gets the settings that run best on THAT hardware - which AI models fit in the graphics memory,
   batch sizes, Fast / Turbo modes where the card is small, the heavier quality options where it is big.
3. If a video is already in the list, the program's AI analysis (🔍 Smart analyse: real resolution, grain,
   black & white, shake, sound ...) looks at it too and fine-tunes the picture settings for that video, on top
   of the hardware choice.
A short report says what was set and why. Nothing is downloaded; everything can still be changed by hand."""
import os
import shutil

GOLD, GOLD_HOVER, GOLD_TEXT = "#FFD700", "#E6C200", "#000000"
LABEL = "Recommended Settings"
_HW = {}


def scan(force=False):
    """-> dict(name, vendor, vram_gb, ram_gb, cores, free_gb, backend). Cached."""
    if _HW and not force:
        return dict(_HW)
    from . import hardware
    hw = hardware.detect("auto")
    ram = 0.0
    try:
        import psutil
        ram = psutil.virtual_memory().total / 1024 ** 3
    except Exception:
        pass
    free = 0.0
    try:
        from .config import FOLDERS
        free = shutil.disk_usage(FOLDERS["temp"] if os.path.isdir(FOLDERS["temp"]) else os.getcwd()).free / 1024 ** 3
    except Exception:
        pass
    _HW.update(name=hw.name, vendor=hw.vendor, backend=hw.backend, vram_gb=float(hw.vram_gb or 0), ram_gb=ram,
               cores=os.cpu_count() or 4, free_gb=free, depth_model=hw.model, batch=hw.batch_size,
               depth_res=hw.depth_resolution)
    return dict(_HW)


def describe(h):
    parts = [h["name"] + (f" ({h['vram_gb']:.0f} GB)" if h["vram_gb"] else "")]
    if h["ram_gb"]:
        parts.append(f"{h['ram_gb']:.0f} GB memory")
    parts.append(f"{h['cores']} processor threads")
    if h["free_gb"]:
        parts.append(f"{h['free_gb']:.0f} GB free for temporary files")
    return " · ".join(parts)


def plan(tab, h):
    """-> (settings {name: value}, reasons [text]) for one tab on this hardware."""
    v, nv, ram = h["vram_gb"], h["vendor"] == "nvidia", h["ram_gb"] or 16
    gpu = h["backend"] != "cpu"
    s, why = {}, []
    speed = "Balanced" if gpu and v >= 6 else "Turbo"
    if tab == "color":
        from .claude_color import NAME as CLAUDE
        if v >= 6:
            s["model"] = CLAUDE
            why.append(f"🤖 Claude Colorizer AI - your {v:.0f} GB card can run its colour models together.")
        else:
            s["model"] = "DeOldify Stable (calm, fewer glitches)"
            why.append("DeOldify Stable - Claude Colorizer AI needs about 6 GB of graphics memory.")
        s["fast"] = v < 16
        why.append("⚡ Fast mode on - the UniFab-style speed-up (key frames get every model)." if s["fast"] else
                   "⚡ Fast mode off - your big card runs every model on every frame at good speed.")
        s["scene_look"] = True
        s["size_gb"] = 4.0
    elif tab == "restore":
        s.update(auto=True, ai=gpu, faces=0.4 if (gpu and v >= 6) else 0.0, stabilize=False, size_gb=4.0)
        why.append("Automatic restoration (the film is measured and every strength chosen).")
        why.append("😊 Face restoration 40%." if s["faces"] else "Face restoration off - it needs a 6 GB+ card.")
        if not gpu:
            why.append("AI clean-up off - no supported graphics card (the processor would be very slow).")
    elif tab == "upscale":
        if v >= 12:
            s.update(model="x4plus", res="4K 2160p", turbo=False)
            why.append("Real-ESRGAN x4plus to 4K - your card has the memory for the sharpest network.")
        elif v >= 8:
            s.update(model="general", res="4K 2160p", turbo=False)
            why.append("Real-ESRGAN General to 4K - the best fit for 8-12 GB.")
        elif v >= 4:
            s.update(model="general", res="Full HD 1080p", turbo=True)
            why.append("Full HD with ⚡ Turbo upscale - smooth on a 4-8 GB card.")
        else:
            s.update(model="classic" if not gpu else "general", res="Full HD 1080p", turbo=True)
            why.append("Full HD, Turbo - a small or no graphics card.")
        s["faces"] = 0.4 if v >= 6 else 0.0
        s["size_gb"] = 5.0
    elif tab == "allinone":
        s["one_pass"] = v >= 10
        why.append("⚡ One pass on - every picture step at once (your card has the memory)." if s["one_pass"] else
                   f"⚡ One pass off - on a {v:.0f} GB card the steps run one after another (all models together "
                   "would not fit; the result is the same).")
        s["titan"] = v >= 16 and ram >= 32
        why.append("🛡 Titan mode on - big card and memory." if s["titan"] else
                   "🛡 Titan mode off - it needs 16 GB+ graphics memory to finish in a sensible time.")
        s["upscale"] = "4K 2160p" if v >= 12 else "Full HD 1080p"
        s["size_gb"] = 5.0
    elif tab == "audio":
        s["method"] = "ai" if (gpu and v >= 4 and ram >= 8) else "classic"
        why.append("AI voice separation (Demucs) for the 5.1 upmix." if s["method"] == "ai" else
                   "Classic FFmpeg surround - AI separation needs a 4 GB+ card and 8 GB memory.")
        s["subs_ok"] = gpu and v >= 4
    elif tab == "3d":
        s.update(model=h["depth_model"], depth_res=h["depth_res"], batch="Auto")
        s["fast_depth"] = v < 12
        s["format"] = "full_sbs"
        s["size_gb"] = 5.0
        why.append(f"Depth model “{h['depth_model']}” at {h['depth_res']} px - the best fit for {v:.0f} GB.")
        why.append("⚡ Fast depth on - the slow models only on key frames." if s["fast_depth"] else
                   "⚡ Fast depth off - your card runs every model on every frame.")
    s["speed"] = speed
    why.append(f"Speed mode “{speed}”.")
    if ram and ram < 12:
        why.append(f"Only {ram:.0f} GB of system memory: close other programs while processing.")
    if h["free_gb"] and h["free_gb"] < 60:
        why.append(f"Only {h['free_gb']:.0f} GB free for temporary files - choose a bigger drive in Advanced → "
                   "Work folder for long films.")
    return s, why


def _set(obj, name, value):
    var = getattr(obj, name, None)
    if var is not None and hasattr(var, "set"):
        try:
            var.set(value)
            return True
        except Exception:
            return False
    return False


def apply(page, tab, s, app=None):
    """Put the recommended values into the tab's controls (only the ones that exist)."""
    app = app or getattr(page, "app", page)
    if "speed" in s:
        _set(app, "speed_var", s["speed"])
    if "size_gb" in s:
        _set(page, "size_var", s["size_gb"])
    if tab == "color":
        _set(page, "model_var", s["model"])
        _set(page, "claude_var", s["model"].startswith("🤖"))
        _set(page, "fast_var", s["fast"])
        _set(page, "scene_look_var", s["scene_look"])
    elif tab == "restore":
        for k, n in (("auto", "auto_var"), ("ai", "ai_var"), ("faces", "faces_var"), ("stabilize", "stab_var")):
            _set(page, n, s[k])
        if hasattr(page, "_toggle"):
            page._toggle()
    elif tab == "upscale":
        from .restore import AI_MODELS
        inv = {v_: k for k, v_ in AI_MODELS.items()}
        _set(page, "model_var", inv.get(s["model"], list(AI_MODELS)[0]))
        _set(page, "res_var", s["res"])
        _set(page, "turbo_var", s["turbo"])
        _set(page, "ufaces", s["faces"])
    elif tab == "allinone":
        _set(page, "onepass_var", s["one_pass"])
        _set(page, "titan_var", s["titan"])
        _set(page, "u_var", s["upscale"])
    elif tab == "audio":
        from .audio import METHODS
        inv = {v_: k for k, v_ in METHODS.items()}
        _set(page, "method_var", inv[s["method"]])
    elif tab == "3d":
        from .config import FORMATS
        _set(page, "model_var", s["model"])
        _set(page, "depthres_var", str(s["depth_res"]))
        _set(page, "batch_var", s["batch"])
        _set(page, "fastdepth_var", s["fast_depth"])
        _set(page, "format_var", FORMATS[s["format"]][0])
    if hasattr(page, "save_settings"):
        try:
            page.save_settings()
        except Exception:
            pass


def run(page, tab, app=None, ask=None):
    """The gold button: scan, set, then (with a video in the list) let the AI analysis fine-tune it."""
    from tkinter import messagebox
    from .config import APP_NAME
    app = app or getattr(page, "app", page)
    h = scan()
    s, why = plan(tab, h)
    apply(page, tab, s, app)
    rows = getattr(page, "rows", None) or []
    smart = ""
    if rows:
        try:
            if tab == "3d" and hasattr(app, "_smart3d"):
                app._smart3d(rows[:1], auto=True)
            elif hasattr(page, "smart"):
                page.smart(rows[:1], auto=True)
            smart = ("\n\n🔍 The AI analysis is now looking at “" + os.path.basename(rows[0].path) +
                     "” and fine-tunes the picture settings for it (shown in the log).")
        except Exception:
            pass
    else:
        smart = "\n\nTip: add a video first and press the button again - the AI analysis then also tunes the " \
                "settings to that video."
    log = getattr(page, "log", None) or getattr(app, "_log", print)
    try:
        log("⭐ Recommended Settings for " + describe(h) + ": " + " ".join(why))
    except Exception:
        pass
    (ask or messagebox.showinfo)(APP_NAME, "⭐ Recommended Settings\n\nYour PC: " + describe(h) + "\n\n• " +
                                 "\n• ".join(why) + smart)
    return s, why


def button(parent, page, tab, app=None, **pack):
    """The gold 'Recommended Settings' button (black text)."""
    import customtkinter as ctk
    b = ctk.CTkButton(parent, text=LABEL, width=170, height=30, corner_radius=10, fg_color=GOLD,
                      hover_color=GOLD_HOVER, text_color=GOLD_TEXT, font=ctk.CTkFont(size=13, weight="bold"),
                      command=lambda: run(page, tab, app=app))
    b.pack(**(pack or dict(side="right")))
    try:
        from .tutorial import Tooltip
        Tooltip(b, "Scans this PC (graphics card and its memory, system memory, processor, free disk space) and "
                   "sets this tab to the settings that run best on it. With a video in the list, the AI analysis "
                   "also tunes the settings to that video. You can still change everything by hand.")
    except Exception:
        pass
    return b
