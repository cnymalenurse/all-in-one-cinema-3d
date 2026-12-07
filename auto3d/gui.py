# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""All In One Cinema 3D Deluxe - modern GUI (customtkinter)."""
import copy
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from .tutorial import Tooltip, HELP, TutorialWindow, info_icon, model_recommendation
from .config import CUSTOM_PREFIX, FOLDERS, FORMATS, MODEL_INFO
from .config import (APP_NAME, APP_VERSION, AUTO, DEPTH_MODELS, DEVICES, MAX_SIZE_GB, MIN_SIZE_GB,
                     PRESETS, JobSettings)

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _DND = True
except Exception:  # drag & drop is optional
    _DND = False

VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".m4v", ".wmv", ".ts", ".m2ts", ".webm", ".mpg", ".mpeg", ".vob")


def row_done(row):
    """True only when a video in a queue has really been finished (“✓ Done → …”, “✓ Saved to …”).
    Other ✓ messages - e.g. “✓ Reference Image ready” - mean the video is still waiting to be processed."""
    f = getattr(row, "finished", None)
    if isinstance(f, bool):             # set by the job itself - overrides the status text
        return f
    try:
        t = row.status.cget("text")
    except Exception:
        return False
    return t.startswith("✓") and ("→" in t or "Saved to" in t or t.rstrip().lower().endswith("done"))

# ---------------------------------------------------------------- theme
BG = "#0d0f14"
CARD = "#161922"
CARD_2 = "#1d212d"
BORDER = "#262b3a"
TEXT = "#e8eaf0"
MUTED = "#8b91a5"
ACCENT = "#7c5cff"
ACCENT_HOVER = "#6a49f0"
GOOD = "#22c55e"
BAD = "#ef4444"
PRESET_COLORS = {"normal": "#3b82f6", "cinema": "#8b5cf6", "popout": "#f43f5e"}
PRESET_ICONS = {"normal": "◐", "cinema": "◉", "popout": "✦"}

SETTINGS_DIR = FOLDERS["settings"]
TAB_COLORS = {"allinone": "#ec4899", "restore": "#10b981", "color": "#f59e0b", "upscale": "#06b6d4",
              "audio": "#a855f7", "3d": "#7c5cff", "help": "#0ea5e9"}
# Tab order = the natural workflow: everything at once, or step by step
# Restore (clean the original) -> Upscale (enlarge, sharper picture) -> Colorize -> 3D (last, on the final video)
PAGE_LABELS = {"allinone": "✨  All-in-One", "restore": "Step 1 · 🧹 Restore", "upscale": "Step 2 · ⬆ Upscale",
               "color": "Step 3 · 🎨 Colorize", "audio": "Step 4 · 🔊 Audio", "3d": "Step 5 · 🎬 3D",
               "help": "❓ Help me"}
# second line of each tab button: what that step does
TAB_HINTS = {"allinone": "every step in one go", "restore": "clean dust, scratches & noise",
             "color": "black & white -> colour", "upscale": "sharper, bigger picture",
             "audio": "5.1 surround & voices", "3d": "convert to 3D - always last",
             "help": "search how to do anything"}
BACKUP_EVERY_MS = 10 * 60 * 1000           # 💾 automatic learning backup
FT_CHECK_MS = 60 * 1000                    # 🌙 overnight fine-tuning: is it time?
TAB_ROWS = [["allinone", "restore", "upscale"], ["color", "audio", "3d"]]     # two rows, read left to right
# recommended file size per tab when no video is analysed yet (every tab saves 1.5-15 GB; when a video is added, 🔍 Smart analysis fine-tunes it
# for that video's resolution and running time):
#   Restore 4 GB / Colorize 4 GB - same resolution as the (mostly SD / 720p) source, 4 GB keeps grain and detail
#   Upscale 5 GB / All-in-One 5 GB - 1080p-4K output needs the most bits
#   3D 5 GB - Full SBS is twice as wide as the movie
OPTIMAL_TIP = ("🏆 OPTIMAL 3D AUTO 1 CLICK - the most realistic 3D this program can make.\n\n"
               "⚠ This is a LONG, demanding process. Expect roughly 3x (or more) the time of a normal conversion - "
               "a full-length film can take many hours; best started in the evening and left overnight.\n\n"
               "What it does, automatically:\n"
               "1. Analyses every movie in the list (resolution, grain, motion, scene cuts, animation or live "
               "action) and sets the AI-optimal 3D settings for each one.\n"
               "2. Makes 3 depth maps of every frame with the 3 best depth models for your graphics card "
               "(Video Depth Anything for steady depth + the most detailed models) and blends them into one.\n"
               "3. Highest depth detail your card can take, edge-aware depth, detail relief, clean 3D edges, "
               "Quality speed mode and each movie's AI-recommended file size (up to 15 GB).\n"
               "4. 🎬 Studio 3D, like a professional conversion studio (Nuke / Resolve / After Effects stereo "
               "work, but automatic): rotoscopes every frame into objects, gives each object its own clean depth "
               "that follows motion (soft edges for hair / smoke), paints the revealed background from the real "
               "picture or with AI painting, eases the depth across cuts and checks + corrects itself all the way "
               "through; the finished movie gets a 3D comfort check.\n"
               "5. Converts the movie(s) to 3D.\n\n"
               "The PC stays awake during the job; you can stop at any time and resume later.")
RECOMMENDED_GB = {"restore": 4.0, "color": 4.0, "upscale": 5.0, "allinone": 5.0, "3d": 5.0}
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")


def fmt_time(sec):
    """⏱ A processing time: 0D 01H 23M 45S (timefmt.py)."""
    from .timefmt import dhms
    return dhms(sec)


class Card(ctk.CTkFrame):
    def __init__(self, master, title=None, step=None, accent=None, **kw):
        super().__init__(master, fg_color=CARD, corner_radius=16, border_width=1,
                         border_color=BORDER, **kw)
        self.badge = None
        if title:
            head = ctk.CTkFrame(self, fg_color="transparent")
            head.pack(fill="x", padx=18, pady=(14, 6))
            if step:
                self.badge = ctk.CTkLabel(head, text=str(step), width=26, height=26, corner_radius=13,
                                          fg_color=accent or ACCENT, text_color="white",
                                          font=ctk.CTkFont(size=13, weight="bold"))
                self.badge.pack(side="left", padx=(0, 10))
            ctk.CTkLabel(head, text=title, text_color=TEXT,
                         font=ctk.CTkFont(size=16, weight="bold")).pack(side="left")
            self.head = head

    def set_step(self, n, color):
        if self.badge is not None:
            self.badge.configure(text=str(n), fg_color=color)


def number_steps(container, accent):
    """Number the step cards 1, 2, 3 … in the order they appear, in the tab's own colour."""
    n = 0
    for w in container.pack_slaves() if hasattr(container, "pack_slaves") else []:
        if isinstance(w, Card) and w.badge is not None:
            n += 1
            w.set_step(n, accent)
    return n


# the workflow, in the order a film is best processed
WORKFLOW = [("restore", "①", "🧹 Restore", "#10b981",
             "Start here with old or damaged films: removes dust, scratches, flicker, noise and camera shake."),
            ("upscale", "②", "⬆ Upscale", "#06b6d4",
             "Enlarges the clean picture to 1080p / 2K / 4K - sharper - and can make motion smoother (frame rate)."),
            ("color", "③", "🎨 Colorize", "#f59e0b",
             "Adds natural colour to black & white films. Works best on the restored, sharper copy from ① and ②."),
            ("audio", "④", "🔊 Audio", "#a855f7",
             "Cleans up the soundtrack (hum, hiss, clicks) and can upmix it to 5.1 / 7.1 surround."),
            ("3d", "⑤", "🎬 3D", "#7c5cff",
             "Last step: turns the finished movie into 3D for your 3D TV, projector or VR headset.")]


class WorkflowStrip(ctk.CTkFrame):
    """'You are here' bar at the top of every tab: ① Restore → ② Upscale → ③ Colorize → ④ Audio → ⑤ 3D."""

    def __init__(self, master, app, current):
        super().__init__(master, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(10, 4))
        for i, (key, num, name, color, _) in enumerate(WORKFLOW):
            on = key == current or (current == "allinone" and key not in ("3d", "audio"))
            ctk.CTkButton(row, text=f"{num} {name}", height=30, corner_radius=15, width=10,
                          fg_color=color if on else CARD_2, hover_color=color,
                          text_color="white" if on else MUTED, font=ctk.CTkFont(size=12, weight="bold"),
                          command=lambda k=key: app.show_page(k)).pack(side="left", expand=True, fill="x",
                                                                       padx=2)
            if i < len(WORKFLOW) - 1:
                ctk.CTkLabel(row, text="→", text_color=MUTED, width=14).pack(side="left")
        if current == "allinone":
            text = ("✨ All-in-One runs Restore, Upscale and Colorize for you in one go - colour is added before "
                    "the picture is enlarged, which is much faster (and it can restore the sound too). "
                    "When it's finished, make the 3D version in ⑤.")
        else:
            i = [w[0] for w in WORKFLOW].index(current)
            text = WORKFLOW[i][4]
            if i < len(WORKFLOW) - 1:
                text += f"   Next: {WORKFLOW[i + 1][1]} {WORKFLOW[i + 1][2]}."
        ctk.CTkLabel(self, text=text, text_color=MUTED, wraplength=520, justify="left",
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=16, pady=(0, 10))


class PresetCard(ctk.CTkFrame):
    def __init__(self, master, preset, on_select):
        super().__init__(master, fg_color=CARD_2, corner_radius=14, border_width=2,
                         border_color=BORDER, cursor="hand2")
        self.key = preset.key
        color = PRESET_COLORS[preset.key]
        self.color = color
        self.icon = ctk.CTkLabel(self, text=PRESET_ICONS[preset.key], text_color=color,
                                 font=ctk.CTkFont(size=30))
        self.icon.pack(pady=(14, 0))
        self.title = ctk.CTkLabel(self, text=preset.name, text_color=TEXT,
                                  font=ctk.CTkFont(size=15, weight="bold"))
        self.title.pack()
        strength = {"normal": 1, "cinema": 2, "popout": 3}[preset.key]
        bars = ctk.CTkFrame(self, fg_color="transparent")
        bars.pack(pady=(6, 4))
        for i in range(3):
            ctk.CTkFrame(bars, width=26, height=6, corner_radius=3,
                         fg_color=color if i < strength else BORDER).pack(side="left", padx=2)
        self.desc = ctk.CTkLabel(self, text=preset.tagline, text_color=MUTED, wraplength=170,
                                 justify="center", font=ctk.CTkFont(size=12))
        self.desc.pack(padx=10, pady=(2, 14))
        for w in (self, self.icon, self.title, self.desc, bars):
            w.bind("<Button-1>", lambda e: on_select(self.key))

    def set_selected(self, sel):
        self.configure(border_color=self.color if sel else BORDER,
                       fg_color="#232838" if sel else CARD_2)


class QueueRow(ctk.CTkFrame):
    def __init__(self, master, path, on_remove, on_scenes=None, scenes_icon="🎬"):
        super().__init__(master, fg_color=CARD_2, corner_radius=10)
        self.path = path
        self.scene_depth = []
        self.scene_color = []          # 🎨 per-scene colour choices (Colorize tab)
        self.scenes_icon = scenes_icon
        ctk.CTkLabel(self, text="🎞", font=ctk.CTkFont(size=18)).pack(side="left", padx=(10, 6), pady=8)
        info = ctk.CTkFrame(self, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(info, text=os.path.basename(path), text_color=TEXT, anchor="w",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(fill="x")
        self.status = ctk.CTkLabel(info, text="Waiting", text_color=MUTED, anchor="w",
                                   font=ctk.CTkFont(size=11))
        self.status.pack(fill="x")
        self.remove_btn = ctk.CTkButton(self, text="✕", width=30, height=30, fg_color="transparent",
                                        hover_color=BORDER, text_color=MUTED,
                                        command=lambda: on_remove(self))
        self.remove_btn.pack(side="right", padx=8)
        self.trim = None                   # ✂ (start s, end s or None) - only that part is processed
        self.trim_btn = ctk.CTkButton(self, text="✂", width=34, height=28, corner_radius=8, fg_color=CARD,
                                      hover_color=ACCENT, font=ctk.CTkFont(size=13), command=self.ask_trim)
        self.trim_btn.pack(side="right", padx=(0, 2))
        try:
            Tooltip(self.trim_btn, "✂ Trim: process only part of this video - e.g. skip the opening credits or do "
                                   "one scene. Enter start and end (like 1:30 or 1:02:00); empty = from the "
                                   "beginning / to the end.")
        except Exception:
            pass
        if on_scenes:
            self.scenes_btn = ctk.CTkButton(self, text=f"{scenes_icon} Scenes", width=86, height=28, corner_radius=8,
                                            fg_color=CARD, hover_color=ACCENT, font=ctk.CTkFont(size=12),
                                            command=lambda: on_scenes(self))
            self.scenes_btn.pack(side="right", padx=(0, 2))

    def ask_trim(self):
        from .quicktest import fmt, parse_time
        a0 = fmt(self.trim[0]) if self.trim and self.trim[0] else ""
        b0 = fmt(self.trim[1]) if self.trim and self.trim[1] else ""
        d = ctk.CTkInputDialog(title="✂ Trim " + os.path.basename(self.path),
                               text="Process only this part.\nStart and end, e.g.  1:30 - 1:45:00\n"
                                    "(leave empty or type 'all' for the whole video)\n\n"
                                    + (f"Now: {a0 or '0:00'} - {b0 or 'end'}" if self.trim else "Now: whole video"))
        val = d.get_input()
        if val is None:
            return
        val = val.strip()
        if not val or val.lower() in ("all", "whole", "none", "-"):
            self.set_trim(None)
            return
        try:
            a_txt, _, b_txt = val.partition("-")
            a, b = parse_time(a_txt) or 0.0, parse_time(b_txt)
            if b is not None and b <= a:
                raise ValueError(val)
        except ValueError:
            messagebox.showerror(APP_NAME, f"“{val}” is not a time range. Example: 1:30 - 1:45:00")
            return
        self.set_trim((a, b))

    def set_trim(self, trim):
        from .quicktest import fmt
        self.trim = trim
        if trim:
            txt = f"✂ {fmt(trim[0])}-{fmt(trim[1]) if trim[1] else 'end'}"
            self.trim_btn.configure(text=txt, width=120, fg_color=ACCENT)
        else:
            self.trim_btn.configure(text="✂", width=34, fg_color=CARD)

    def scenes_changed(self):
        n = len(self.scene_depth) + len(self.scene_color)
        ic = getattr(self, "scenes_icon", "🎬")
        if getattr(self, "scenes_btn", None):
            self.scenes_btn.configure(text=f"{ic} {n} scene{'s' if n != 1 else ''}" if n else f"{ic} Scenes",
                                      fg_color=ACCENT if n else CARD)

    def set_status(self, text, color=MUTED):
        self.status.configure(text=text, text_color=color)

    def set_finished(self, out_path, on_save_to, on_3d=None):
        """Show Play / Show in folder / Save to… buttons for a finished 3D movie."""
        self.out_path = out_path
        if getattr(self, "done_bar", None):
            self.done_bar.destroy()
        self.done_bar = bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(side="right", padx=(0, 4), before=self.remove_btn)
        btn = dict(height=28, corner_radius=8, font=ctk.CTkFont(size=12, weight="bold"))
        if on_3d:
            ctk.CTkButton(bar, text="→ Make 3D", width=92, fg_color="#8b5cf6", hover_color="#7c3aed",
                          command=lambda: on_3d(self), **btn).pack(side="left", padx=2)
        ctk.CTkButton(bar, text="💾 Save to…", width=96, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                      command=lambda: on_save_to(self), **btn).pack(side="left", padx=2)
        ctk.CTkButton(bar, text="📂 Show", width=70, fg_color=BORDER, hover_color=CARD,
                      command=self.show_in_folder, **btn).pack(side="left", padx=2)
        ctk.CTkButton(bar, text="▶ Play", width=64, fg_color=BORDER, hover_color=CARD,
                      command=self.play, **btn).pack(side="left", padx=2)

    def show_in_folder(self):
        p = getattr(self, "out_path", None)
        if p and os.path.exists(p) and sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])

    def play(self):
        p = getattr(self, "out_path", None)
        if p and os.path.exists(p) and sys.platform == "win32":
            os.startfile(p)


_Base = ctk.CTk
if _DND:
    class _Base(ctk.CTk, TkinterDnD.DnDWrapper):  # type: ignore
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.TkdndVersion = TkinterDnD._require(self)


class App(_Base):
    def report_callback_exception(self, exc_type, exc, tb):
        detail = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            from .error_report import write
            path = write("Window action", error=exc, tb=detail,
                         log_file=getattr(self, "log_file", None))
            message = "{}\n\nError report saved to:\n{}".format(exc, path)
        except Exception as report_error:
            print(detail, file=sys.stderr)
            print("Could not save error report: {}".format(report_error), file=sys.stderr)
            message = "{}\n\nCould not save an error report: {}".format(exc, report_error)
        messagebox.showerror(APP_NAME, message, parent=self)

    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        try:                                            # 🔭 models the scout adopted join the menus first
            from .model_scout import register
            register()
        except Exception:
            pass
        super().__init__()
        from .netguard import set_busy_check
        set_busy_check(lambda: self.busy_tool())        # 🚦 no uploads / downloads while a video job runs
        from .uiq import UIQueue
        self.ui = UIQueue(self)       # thread-safe screen updates
        self.title(f"{APP_NAME}")
        self.geometry("1320x860")
        self.minsize(1120, 760)
        self.configure(fg_color=BG)
        ico = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "icon.ico")
        if os.path.exists(ico):
            try:
                self.iconbitmap(ico)
            except Exception:
                pass

        from . import config as _cfg
        _cfg.ALLOW_COLOUR_DOWNLOAD = False      # 🎨 colour models: installed beforehand, never while colorizing
        self.settings = self._load_settings()
        self._apply_work_dir(self.settings_extra.get("work_dir"))     # 📂 temporary files on your fastest drive
        self.custom_models = dict(self.settings_extra.get("custom_models", {}))
        if self.settings.model.startswith(CUSTOM_PREFIX) and \
                self.settings.model[len(CUSTOM_PREFIX):] not in self.custom_models:
            self.settings.model = AUTO
        self.rows = []
        self.msgs = queue.Queue()
        self.worker = None
        self.stop_event = threading.Event()
        self.preview_images = None
        self.preview_mode = ctk.StringVar(value="3D frame")
        self.output_dir = ctk.StringVar(value=self.settings_extra.get("output_dir") or FOLDERS["output"])
        self.log_file = os.path.join(FOLDERS["logs"], time.strftime("session_%Y-%m-%d_%H-%M-%S.log"))
        try:                                    # 🛩 black box: did the last run close by itself?
            from . import blackbox
            self._last_run = blackbox.start(self.log_file)
        except Exception:
            self._last_run = None

        from . import sounds
        sounds.ENABLED = bool(self.settings_extra.get("sound", True))
        self._build()
        self._select_preset(self.settings.preset)
        last = self.settings_extra.get("last_tab", "3d")      # reopen on the tab used last time
        if last in PAGE_LABELS and last != "3d":
            self.after(50, lambda: self.show_page(last))
        self.after(100, self._poll)
        self.after(300, self._detect_gpu)
        self.after(800, self._hover_help)
        pass      # 🤖 Claude Colorizer AI learns from all example photos
        self.after(6000, self._finish_pending_deletes)  # 🧹 working files that were still in use last time
        self.after(1500, self._start_guard)              # 🛡 hardware safety guard
        self.after(9000, self._speed_checks)             # ⚡ fastest drive (once) + graphics driver
        if self.settings_extra.get("open_project"):          # 💾 a project is being opened
            self.after(1200, self._open_pending_project)
        self.hw_profile = None
        if self.settings_extra.get("show_guide", True):
            self.after(900, self._open_guide)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(1500, lambda: self.restore_freeup(startup=True))   # undo a pause left by a crash / power cut
        self.after(3000, self._check_colour_models)
        self.after(4500, self._check_cuda)

    # ------------------------------------------------------------ 🎨 colour models installed?
    def _check_colour_models(self):
        """At start: if a colour model is missing (e.g. the install was interrupted), offer to install it now -
        so nothing is ever downloaded in the middle of a colorize job."""
        def work():
            try:
                from .vc_colorizer import Colorizer, ColorSettings, ENGINES
                eng = Colorizer(ColorSettings())._engine()
                miss = [(n, "") for i, n in enumerate(ENGINES) if not eng.neural_runtime_for_model(i).verify()]
            except Exception:
                miss = []
            if miss:      # downloads stay opt-in: only tell the user where to install them
                self.ui.put(lambda: self._log("🎨 Colorizer engines not installed yet: " + ", ".join(n for n, _ in miss)
                                              + " - open the Colorize tab to install them."))
        threading.Thread(target=work, daemon=True).start()

    def _check_cuda(self):
        """At start: one log line saying every AI engine runs on CUDA - or which one doesn't (and what to do)."""
        def work():
            try:
                from .hardware import detect
                if detect().vendor != "nvidia":
                    return
                from .cuda_check import report
                res = report()
            except Exception as e:      # noqa
                self.ui.put(lambda e=e: self._log(f"CUDA check: {type(e).__name__}: {e}"))
                return
            bad = [(n, d) for n, ok, d in res if not ok]
            if not bad:
                self.ui.put(lambda: self._log("✓ CUDA: PyTorch, ONNX Runtime and Whisper all run on the graphics card"))
            for n, d in bad:
                self.ui.put(lambda n=n, d=d: self._log(f"⚠ NOT on CUDA - {n}: {d}"))
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ ⚡ power plan (the 🚀 app closing was removed)
    FREEUP_STATE = os.path.join(SETTINGS_DIR, "freeup_state.json")      # only read: older versions' leftovers

    POWER_STATE = os.path.join(SETTINGS_DIR, "power_state.json")

    def free_up_for_job(self):
        """Called by every Start button: ⚡ high-performance power plan + stay awake (unless switched off).
        Nothing is asked and no other program is closed or paused."""
        if self.settings_extra.get("power_boost", True) and not getattr(self, "_power_active", False):
            try:
                from .powerplan import boost
                self._power_active = bool(boost(self.POWER_STATE, log=self._log))
            except Exception as e:      # noqa
                self._log(f"⚡ power plan: {type(e).__name__}")

    def restore_freeup(self, startup=False, force=False):
        """Resume / restart what was stopped - when the job ends (unless another job runs), on close, at start."""
        if not force and not startup and self.busy_tool():
            return
        try:                                    # ⚡ your own power plan back, sleep allowed again
            from .powerplan import restore as power_restore
            power_restore(self.POWER_STATE, log=self._log)
        except Exception:
            pass
        self._power_active = False
        try:                                    # apps an OLDER version left paused / closed: back on
            from .freeup import restore
            n = restore(self.FREEUP_STATE, log=self._log)
            if n and startup:
                self._log("Background apps stopped by an older version were started again.")
        except Exception as e:      # noqa
            self._log(f"could not restore background apps: {type(e).__name__}")

    # ------------------------------------------------------------ settings
    def _load_settings(self):
        self.settings_extra = {}
        from .machine_profile import scan_hardware
        from .first_run import defaults
        self.machine_profile = scan_hardware(
            profile_path=os.path.join(SETTINGS_DIR, "safe_hardware_profile.json"),
            install_dir=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self._first_run_install = not os.path.exists(SETTINGS_FILE)
        if self._first_run_install:
            d = defaults(self.machine_profile)
            os.makedirs(SETTINGS_DIR, exist_ok=True)
            temporary = SETTINGS_FILE + ".tmp"
            with open(temporary, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=2)
            os.replace(temporary, SETTINGS_FILE)
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.settings_extra = d.get("extra", {})
            self._clean_folders(self.settings_extra)
            js = JobSettings.from_dict(d.get("job", {}))
            return js
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            raise RuntimeError(f"Could not read saved settings at {SETTINGS_FILE}; "
                               "the existing file has not been replaced.") from exc

    @staticmethod
    def _folder_ok(path):
        """A saved folder is used only if it is valid on THIS PC (exists or can be created)."""
        if not isinstance(path, str) or not path.strip():
            return False
        if sys.platform == "win32" and (path.startswith("/") or ":" not in path[:3] and not path.startswith("\\\\")):
            return False                     # e.g. a Linux path from another computer
        if os.path.isdir(path):
            return True
        try:
            os.makedirs(path, exist_ok=True)
            return True
        except OSError:
            return False

    def _clean_folders(self, ex):
        """Saved output / work folders that don't exist on this PC fall back to the defaults."""
        for k in list(ex):
            if (k == "output_dir" or k.endswith("_output_dir") or k == "work_dir") and not self._folder_ok(ex[k]):
                ex.pop(k, None)

    def _save_settings(self):
        try:
            os.makedirs(SETTINGS_DIR, exist_ok=True)
            self.settings_extra["output_dir"] = self.output_dir.get()
            self.settings_extra["custom_models"] = self.custom_models
            for page in list(getattr(self, "pages", {}).values()):
                save = getattr(page, "save_settings", None)
                if save is not None:
                    save()
            temporary = SETTINGS_FILE + ".tmp"
            with open(temporary, "w", encoding="utf-8") as f:
                json.dump({"job": self._collect().to_dict(), "extra": self.settings_extra}, f, indent=2)
            os.replace(temporary, SETTINGS_FILE)
        except Exception as exc:
            print("Could not save settings:", exc, flush=True)

    def _migrate(self, js):
        """One-time update of saved settings to the re-tuned defaults (MP4 everywhere, best sizes,
        edge-aware depth). Runs once; later changes by the user are kept."""
        ex = self.settings_extra
        if not ex.get("sizes_v4"):          # recommended file size per tab (1.5-5 GB) - set once
            for key, gb in RECOMMENDED_GB.items():
                if key == "3d":
                    js.target_size_gb = gb
                for k in ((key, "colorize") if key == "color" else (key,)):   # Colorize saves as "colorize"
                    if isinstance(ex.get(k), dict):
                        ex[k]["target_size_gb"] = gb
            ex["sizes_v4"] = True
        if not ex.get("faces_on_v5"):       # 😊 face restoration is now on by default - set once
            for key in ("restore", "upscale"):
                d = ex.get(key)
                if isinstance(d, dict) and not float(d.get("faces", 0) or 0):
                    d["faces"] = 0.4
            a = ex.get("allinone")
            for k in ("restore_cfg", "upscale_cfg"):
                d = a.get(k) if isinstance(a, dict) else None
                if isinstance(d, dict) and not float(d.get("faces", 0) or 0):
                    d["faces"] = 0.4
            ex["faces_on_v5"] = True
        if ex.get("defaults_v3"):
            return js
        js.container = "mp4"
        js.target_size_gb = max(js.target_size_gb, 5.0)
        if not js.d_guided:
            js.d_guided = 0.3
        sizes = {"color": 5.0, "colorize": 5.0, "restore": 5.0, "upscale": 5.0, "allinone": 5.0}
        for key in ("color", "colorize", "restore", "upscale", "allinone", "audio"):
            d = ex.get(key)
            if isinstance(d, dict):
                d["output_format"] = "mp4"
                if key in sizes:
                    d["target_size_gb"] = max(float(d.get("target_size_gb", 0) or 0), sizes[key])
        ex["defaults_v3"] = True
        return js

    # ------------------------------------------------------------ layout
    def _build(self):
        s = self.settings
        # header
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(18, 8))
        logo = ctk.CTkFrame(header, fg_color="transparent")
        logo.pack(side="left")
        glasses = os.path.join(FOLDERS["assets"], "glasses.png")
        if os.path.exists(glasses):
            gimg = Image.open(glasses)
            self._glasses_img = ctk.CTkImage(light_image=gimg, dark_image=gimg, size=(90, 32))
            ctk.CTkLabel(logo, text="", image=self._glasses_img).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(logo, text="Cinema ", text_color=MUTED,
                     font=ctk.CTkFont(size=28)).pack(side="left")
        ctk.CTkLabel(logo, text="Auto", text_color=TEXT,
                     font=ctk.CTkFont(size=28, weight="bold")).pack(side="left")
        ctk.CTkLabel(logo, text="3D", text_color=ACCENT,
                     font=ctk.CTkFont(size=28, weight="bold")).pack(side="left")
        ctk.CTkLabel(logo, text=" Deluxe", text_color="#f59e0b",
                     font=ctk.CTkFont(size=28, weight="bold", slant="italic")).pack(side="left")
        ctk.CTkLabel(header, text="   Turn any 2D movie into 3D (SBS or Over-Under), automatically",
                     text_color=MUTED, font=ctk.CTkFont(size=13)).pack(side="left", pady=(8, 0))
        self.gpu_badge = ctk.CTkLabel(header, text="  Detecting GPU…  ", corner_radius=12,
                                      fg_color=CARD_2, text_color=MUTED, height=28,
                                      font=ctk.CTkFont(size=12, weight="bold"))
        self.gpu_badge.pack(side="right")
        from .accelerator import SPEED_MODES
        from .tutorial import info_icon as _info
        self.speed_var = ctk.StringVar(value=self.settings.speed if self.settings.speed in SPEED_MODES else "Balanced")
        self.speed_optimized_var = ctk.BooleanVar(value=True)
        self.settings_extra["speed_optimized"] = True
        self.speed_optimized_var.trace_add("write", self._speed_optimized_changed)
        speed_switch = ctk.CTkSwitch(header, text="Speed optimized", variable=self.speed_optimized_var,
                                    width=150)
        speed_switch.pack(side="right", padx=8)
        _info(header, "For new jobs, uses Turbo 3D, faster upscaling and classic FFmpeg audio upmix instead of AI "
                      "separation. Colorizer uses Fast quality. Results can differ; switch off to return to "
                      "your own settings for this session. Starts ON each time the program opens. "
                      "Available for every video tab.").pack(side="right")
        sp = ctk.CTkFrame(header, fg_color="transparent")
        sp.pack(side="right", padx=(8, 0))
        ctk.CTkLabel(sp, text="⚡", text_color="#f59e0b", font=ctk.CTkFont(size=16)).pack(side="left")
        ctk.CTkOptionMenu(sp, values=list(SPEED_MODES), variable=self.speed_var, width=112, height=30,
                          fg_color=CARD_2, button_color=BORDER, button_hover_color=ACCENT).pack(side="left", padx=4)
        _info(sp, "Turbo engine speed mode (all tools):\n• Quality - " + SPEED_MODES["Quality"]["desc"] +
              "\n• Balanced - " + SPEED_MODES["Balanced"]["desc"] + "\n• Turbo - " + SPEED_MODES["Turbo"]["desc"] +
              "\nAll modes also use GPU video decoding and auto-tune the batch size.").pack(side="left")
        # 🎞 video codec for every tool: H.265 (plays everywhere) or AV1 (sharper at the same size)
        from . import ffmpeg_io as _fio
        cx = self.settings_extra.get("codec")
        self.codec_var = ctk.StringVar(value={"av1": "AV1", "av1grain": "AV1 + grain"}.get(cx, "H.265"))
        _fio.CODEC = "av1" if cx in ("av1", "av1grain") else "hevc"
        _fio.FILM_GRAIN = 8 if cx == "av1grain" else 0
        cd = ctk.CTkFrame(header, fg_color="transparent")
        cd.pack(side="right", padx=(8, 0))
        ctk.CTkLabel(cd, text="🎞", font=ctk.CTkFont(size=15)).pack(side="left")
        ctk.CTkSegmentedButton(cd, values=["H.265", "AV1", "AV1 + grain"], variable=self.codec_var, height=30,
                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
                               command=self._set_codec).pack(side="left", padx=4)
        _info(cd, "Video codec for all tools.\n• H.265 - plays on practically every 3D TV, projector, "
                  "media player and headset.\n• AV1 - noticeably sharper at the same file size (best for Full "
                  "SBS / 4K). Uses the AV1 encoder of RTX 40 / RX 7000 / Intel Arc cards, otherwise the "
                  "SVT-AV1 CPU encoder. Check your TV or player supports AV1 before using it.\n• AV1 + grain - for grainy "
                  "film: the grain is removed before compressing and re-created by the player, so the bits go "
                  "to the picture instead of the grain. Uses the slower SVT-AV1 CPU encoder; helps most at "
                  "low file sizes.").pack(side="left")
        self.page_var = ctk.StringVar(value=PAGE_LABELS["3d"])
        # tabs: their own two rows below the header, numbered in the order of the work, full names readable
        self.tabbar = ctk.CTkFrame(self, fg_color="transparent")
        self.tabbar.pack(fill="x", padx=24, pady=(0, 6), after=header)
        self.tab_btns = {}
        for r, keys in enumerate(TAB_ROWS):
            for c, key in enumerate(keys):
                self.tabbar.grid_columnconfigure(c, weight=1, uniform="tabs")
                b = ctk.CTkButton(self.tabbar, text=f"{PAGE_LABELS[key]}\n{TAB_HINTS[key]}", height=50,
                                  corner_radius=12, fg_color=CARD_2, hover_color=BORDER, text_color=TEXT,
                                  border_width=2, border_color=CARD_2, font=ctk.CTkFont(size=14, weight="bold"),
                                  command=lambda k=key: self.show_page(k))
                b.grid(row=r, column=c, sticky="ew", padx=4, pady=3)
                self.tab_btns[key] = b
                try:                                  # hover help: what this step does
                    from .tooltips import TABS, HoverBox
                    tip = TABS.get({"allinone": "all in one", "color": "colorize"}.get(key, key))
                    if tip:
                        HoverBox(b, tip)
                except Exception:
                    pass
        # 🎨 AI Photos (top) and ❓ Help (bottom): a narrower column at the end of both rows
        self.tabbar.grid_columnconfigure(3, weight=0, minsize=190)
        hb = ctk.CTkButton(self.tabbar, text=f"{PAGE_LABELS['help']}\n{TAB_HINTS['help']}", width=190,
                           height=50, corner_radius=12, fg_color=CARD_2, hover_color=BORDER, text_color=TEXT,
                           border_width=2, border_color=CARD_2, font=ctk.CTkFont(size=14, weight="bold"),
                           command=lambda: self.show_page("help"))
        hb.grid(row=0, column=3, rowspan=2, sticky="nsew", padx=4, pady=3)
        self.tab_btns["help"] = hb
        try:
            Tooltip(hb, "❓ Help: type what you want to do (for example 'colorize', 'watch on Quest', 'remove "
                        "logo') and get step-by-step answers. Also opens with the F1 key.")
        except Exception:
            pass
        self.bind_all("<F1>", lambda e: self.show_page("help"))
        self._shortcuts()                               # ⌨ Ctrl+O, F5, Esc, Ctrl+1…7, Ctrl+R, Ctrl+Shift+F / S
        self._paint_tabs("3d")
        self.after(30000, self._heartbeat)              # 🩺 health lines in the log while a job runs
        if getattr(self, "_last_run", None):
            self.after(1500, self._show_last_run)
        try:                                             # ⚡ first start / new hardware: test & tune this PC first
            from . import pc_tune as _PT
            tune_first = _PT.needed()
        except Exception:
            tune_first = False
        held = []                                        # (startup windows wait until the test has finished)

        def later(ms, fn):
            if tune_first:
                held.append(fn)
            else:
                self.after(ms, fn)
        later(4000, self._offer_restore)                # 💾 fresh install + a learning backup -> restore it?
        later(7000, self._check_virtual_memory)         # 🧠 page file off / too small -> 🛠 Fix it for me
        try:                                             # 🛠 fixes chosen earlier (safe memory / CPU encoder)
            from . import fixes
            if self.settings_extra.get("safe_memory"):
                self.after(1500, lambda: fixes.safe_memory(None))
            if self.settings_extra.get("cpu_encoder"):
                fixes.cpu_encoder(None)
        except Exception:
            pass
        try:
            from . import versions
            versions.ENABLED = bool(self.settings_extra.get("keep_versions", True))
            if (self.settings_extra.get("watch") or {}).get("on"):
                self.watch_config()
        except Exception:
            pass
        fresh = self._first_run_install or len([k for k in self.settings_extra if not k.startswith("_")]) <= 2
        seen_v = self.settings_extra.get("seen_version")
        if not fresh and seen_v != APP_VERSION:          # ✨ updated: what's new (once)
            self.settings_extra["seen_version"] = APP_VERSION
            from .whatsnew import notes
            if notes(APP_VERSION):
                later(9000, lambda: self._tools_menu("✨ What's new…"))
        elif fresh:
            self.settings_extra["seen_version"] = APP_VERSION
        self.after(200, lambda: self.set_mode(self.settings_extra.get("mode", "beginner" if fresh else "advanced")))
        if not self.settings_extra.get("welcome_done"):  # 🏁 the very first start
            later(2500, lambda: self.open_start_screen(first=True))
        self.after(BACKUP_EVERY_MS, self._auto_backup)  # 💾 every 10 minutes (only when something was learned)
        try:                                            # ⬆ once a week: newer versions, tested on this PC first
            from .updates_gui import background_check
            background_check(self)
        except Exception:
            pass
        try:                                            # ⚡ first start / new hardware: the test opens first, stays
            from .pctune_gui import first_start         #    in front and blocks every job until it has finished
            if tune_first and not first_start(
                    self, on_done=lambda: [self.after(800 + 1500 * i, f) for i, f in enumerate(held)]):
                for i, f in enumerate(held):
                    self.after(800 + 1500 * i, f)
        except Exception:
            for i, f in enumerate(held):
                self.after(800 + 1500 * i, f)
        try:                                            # 🧹 at every start: files no longer needed are deleted
            from .cleanup import later as cleanup_later
            cleanup_later(self, full=True, delay_ms=60_000)
        except Exception:
            pass
        try:                                            # 🔭 once a month: new free models, only if better
            from .scout_gui import monthly as scout_monthly
            scout_monthly(self)
        except Exception:
            pass
        self._ft_thread, self._ft_stop = None, None
        self.after(FT_CHECK_MS, self._ft_tick)          # 🌙 overnight fine-tuning
        from .jobqueue import AFTER
        self.when_done = ctk.StringVar(value=AFTER[0])          # ⏻ this session only (never saved)
        wd = ctk.CTkOptionMenu(header, values=["When finished: " + a for a in AFTER], width=210, height=30,
                               fg_color=CARD_2, button_color=BORDER, button_hover_color=ACCENT,
                               command=lambda v: self.when_done.set(v.replace("When finished: ", "")))
        wd.set("When finished: " + AFTER[0])
        wd.pack(side="right", padx=(8, 0))
        try:
            Tooltip(wd, "⏻ What the PC does when the last running job (any tab) is finished: nothing, sleep, or shut "
                        "down (2-minute countdown you can cancel). Resets to 'Do nothing' every time the program "
                        "starts. The 🌙 Queue has its own setting.")
        except Exception:
            pass
        self._when_done_menu = wd
        from .welcome import Modes                       # 🧑 Beginner / 🛠 Advanced
        self._modes = Modes()
        self.mode_btn = ctk.CTkSegmentedButton(header, values=["🧑 Beginner", "🛠 Advanced"], selected_color=ACCENT,
                                               command=self.set_mode)
        self.mode_btn.pack(side="right", padx=(8, 0))
        try:
            Tooltip(self.mode_btn, "🧑 Beginner: only what you need - add a video, ▶ Start. The expert settings are "
                                   "hidden (they keep their values). 🛠 Advanced: everything.")
        except Exception:
            pass
        TOOLS_MENU = ["☰ Tools", "⚡ Test & tune this PC…", "🔋 Low-power mode…", "🖌 Fix the colours of an area…", "⬆ Updates…", "🔭 Model scout…", "🧠 Learning brain…", "🎓 Colour tutor…", "🌐 Publish this version to GitHub…", "🆚 A/B compare…", "📁 Watch folder…", "📊 Statistics…", "↶ Previous versions…",
                      "⌨ Keyboard shortcuts…", "✨ What's new…", "📜 License…"]
        tm = ctk.CTkOptionMenu(header, values=TOOLS_MENU, width=120, height=30, fg_color=CARD_2, button_color=BORDER,
                               button_hover_color=ACCENT, command=self._tools_menu)
        tm.set("☰ Tools")
        tm.pack(side="right", padx=(8, 0))
        self._tools_btn = tm
        sb = ctk.CTkButton(header, text="🏁 Start here", width=110, height=30, corner_radius=12, fg_color=CARD_2,
                           hover_color=ACCENT, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                           command=self.open_start_screen)
        sb.pack(side="right", padx=(8, 0))
        try:
            Tooltip(sb, "🏁 What do you want to make? Big buttons that set up the right tab for you.")
        except Exception:
            pass
        fsb = ctk.CTkButton(header, text="📦 Final step…", width=130, height=30, corner_radius=12, fg_color=CARD_2,
                            hover_color=ACCENT, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                            command=self.open_final_step)
        fsb.pack(side="right", padx=(8, 0))
        try:
            Tooltip(fsb, "📦 Final step for any movie (like HandBrake, built in): choose its size - the 🤖 recommended "
                         "size for good quality is suggested - and MP4 or MKV. The original aspect ratio and frame "
                         "rate are always kept. Every action is asked first. It also opens by itself after a job "
                         "when a movie is bigger than recommended or not the file type you chose.")
        except Exception:
            pass
        # 🛡 hardware safety guard: live readings; click to switch it off / on
        from .safety_guard import GUARD
        GUARD.enabled = bool(self.settings_extra.get("safety_guard", True))
        from .safety_guard import LOW_POWER_MODES
        if self.settings_extra.get("low_power") in LOW_POWER_MODES:     # 🔋
            GUARD.low_power = self.settings_extra["low_power"]
        self.guard_badge = ctk.CTkButton(header, text="🛡 …", width=200, height=30, corner_radius=12, fg_color=CARD_2,
                                         hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                                         command=self._toggle_guard)
        self.guard_badge.pack(side="right", padx=(8, 0))
        try:
            Tooltip(self.guard_badge, "🛡 Hardware safety guard (on by default): a running job PAUSES - it is never "
                                      "stopped - if the graphics card reaches 87 °C (continues at 78 °C), if less "
                                      "than 1 GB memory or 2 GB temporary-drive space is left, or a laptop on "
                                      "battery drops to 20%. It continues by itself when it is safe again. Click "
                                      "to switch the guard off or on.")
        except Exception:
            pass
        ctk.CTkButton(header, text="ⓘ  About", width=90, height=30, corner_radius=12, fg_color=CARD_2,
                      hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                      command=self._open_about).pack(side="right", padx=(8, 0))
        ctk.CTkButton(header, text="?  Guide", width=90, height=30, corner_radius=12, fg_color=CARD_2,
                      hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                      command=self._open_guide).pack(side="right", padx=8)
        ctk.CTkButton(header, text="🌙  Queue", width=96, height=30, corner_radius=12, fg_color=CARD_2,
                      hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                      command=self._open_queue).pack(side="right", padx=(8, 0))
        ctk.CTkButton(header, text="🩺  Self-test", width=110, height=30, corner_radius=12, fg_color=CARD_2,
                      hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                      command=self._open_selftest).pack(side="right")
        rb = ctk.CTkButton(header, text="🛠  Repair", width=96, height=30, corner_radius=12, fg_color=CARD_2,
                           hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                           command=self._open_repair)
        rb.pack(side="right", padx=(8, 0))
        try:
            Tooltip(rb, "🛠 Repair broken video files: rips from damaged discs, interrupted downloads, files that "
                        "won't open, stutter, jump or lose their sound. A repaired copy is saved next to the file "
                        "('(Repaired)'); the original is never changed.")
        except Exception:
            pass
        ctk.CTkButton(header, text="🧾  Report", width=96, height=30, corner_radius=12, fg_color=CARD_2,
                      hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"),
                      command=self._make_report).pack(side="right", padx=(0, 8))
        self.proj_btn = ctk.CTkButton(header, text="💾  Project", width=100, height=30, corner_radius=12,
                                      fg_color=CARD_2, hover_color=BORDER, text_color=TEXT,
                                      font=ctk.CTkFont(size=12, weight="bold"), command=self._project_menu)
        self.proj_btn.pack(side="right", padx=(0, 8))

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(4, 0))
        self.page3d = body
        self.pages = {}
        body.grid_columnconfigure(0, weight=5, uniform="c")
        body.grid_columnconfigure(1, weight=6, uniform="c")
        body.grid_rowconfigure(0, weight=1)
        left = ctk.CTkScrollableFrame(body, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = ctk.CTkFrame(body, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        WorkflowStrip(left, self, "3d").pack(fill="x", pady=(0, 14))
        # ---- step 1: movies
        c1 = Card(left, "Add your movies", step=1)
        c1.pack(fill="x", pady=(0, 14))
        btns = ctk.CTkFrame(c1.head, fg_color="transparent")
        btns.pack(side="right")
        ctk.CTkButton(btns, text="＋  Add movies", width=120, height=32, corner_radius=10,
                      fg_color=ACCENT, hover_color=ACCENT_HOVER,
                      font=ctk.CTkFont(size=13, weight="bold"), command=self._add_files).pack(side="left")
        ctk.CTkButton(btns, text="Clear", width=60, height=32, corner_radius=10,
                      fg_color=CARD_2, hover_color=BORDER, command=self._clear_queue).pack(side="left", padx=(6, 0))
        self.smart_btn = ctk.CTkButton(btns, text="🔍 Smart analyse", width=130, height=32, corner_radius=10,
                                       fg_color=CARD_2, hover_color=ACCENT, command=lambda: self._smart3d())
        self.smart_btn.pack(side="left", padx=(6, 0))
        from .automatic_settings import add_switch
        self.automatic_settings_var = add_switch(c1, self, "3d")
        Tooltip(self.smart_btn, "Looks at each movie and sets the best 3D settings for it (depth models, depth "
                                "detail, edge and anti-flicker filters), then shows a report with tips. Runs "
                                "automatically when you add movies.")
        self.queue_box = ctk.CTkFrame(c1, fg_color="transparent")
        self.queue_box.pack(fill="x", padx=18, pady=(4, 16))
        self.drop_hint = ctk.CTkLabel(
            self.queue_box, height=90, corner_radius=12, fg_color=CARD_2, text_color=MUTED,
            text=("Drag & drop movie files here\nor click “Add movies”" if _DND
                  else "Click “Add movies” to choose files"),
            font=ctk.CTkFont(size=13))
        self.drop_hint.pack(fill="x")
        self.drop_hint.bind("<Button-1>", lambda e: self._add_files())
        if _DND:
            for w in (self, self.drop_hint):
                try:
                    w.drop_target_register(DND_FILES)
                    w.dnd_bind("<<Drop>>", self._on_drop)
                except Exception:
                    pass

        # 💾 "Save finished movies to" - right under "Add your movies"
        from .files_bar import FilesBar
        self.files_bar = FilesBar(left, self.output_dir, self._pick_output, self._open_output,
                                  ACCENT, ACCENT_HOVER, word="movie",
                                  out_placeholder="Leave empty = same folder as the movie")
        self.files_bar.pack(fill="x", pady=(0, 14))
        quick = self.files_bar.extra
        self.files_bar.show_extra()
        ctk.CTkLabel(quick, text="Quick:", text_color=MUTED, font=ctk.CTkFont(size=11)).pack(side="left")
        for text, fn in (("3D Movies folder", lambda: self.output_dir.set(FOLDERS["output"])),
                         ("Next to original", lambda: self.output_dir.set("")),
                         ("Desktop", lambda: self.output_dir.set(os.path.join(os.path.expanduser("~"), "Desktop"))),
                         ("Other drive…", self._pick_output)):
            ctk.CTkButton(quick, text=text, height=24, width=10, corner_radius=12, fg_color=CARD_2,
                          hover_color=BORDER, text_color=MUTED, font=ctk.CTkFont(size=11),
                          command=fn).pack(side="left", padx=3)
        self.space_lbl = ctk.CTkLabel(quick, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.space_lbl.pack(side="right")
        self.output_dir.trace_add("write", lambda *a: self._update_space())

        # ---- step 2: effect
        c2 = Card(left, "Choose your 3D effect", step=2)
        c2.pack(fill="x", pady=(0, 14))
        info_icon(c2.head, HELP["effect"]).pack(side="left", padx=8)
        grid = ctk.CTkFrame(c2, fg_color="transparent")
        grid.pack(fill="x", padx=14, pady=(4, 8))
        self.preset_cards = {}
        for i, key in enumerate(("normal", "cinema", "popout")):
            grid.grid_columnconfigure(i, weight=1, uniform="p")
            pc = PresetCard(grid, PRESETS[key], self._select_preset)
            pc.grid(row=0, column=i, sticky="nsew", padx=4)
            self.preset_cards[key] = pc
        self.auto_var = ctk.BooleanVar(value=s.auto_adjust)
        auto_row = ctk.CTkFrame(c2, fg_color="transparent")
        auto_row.pack(fill="x", padx=18, pady=(4, 14))
        ctk.CTkSwitch(auto_row, text="Smart auto-adjust per movie & scene", variable=self.auto_var,
                      progress_color=ACCENT, font=ctk.CTkFont(size=13)).pack(side="left")
        info_icon(auto_row, HELP["auto"]).pack(side="left", padx=6)
        self._tip_label = ctk.CTkLabel(c2, text="Detects black bars, scene cuts, close-ups and edge pop-out, "
                                       "and tunes depth & focus point for every scene.",
                                       text_color=MUTED, wraplength=520, justify="left",
                                       font=ctk.CTkFont(size=12))
        self._tip_label.pack(fill="x", padx=18, pady=(0, 14))

        # ---- step 3: output
        c3 = Card(left, "Output", step=3)
        c3.pack(fill="x", pady=(0, 14))
        f = ctk.CTkFrame(c3, fg_color="transparent")
        f.pack(fill="x", padx=18, pady=(2, 16))
        f.grid_columnconfigure(1, weight=1)

        def label(r, t, key=None):
            box = ctk.CTkFrame(f, fg_color="transparent")
            box.grid(row=r, column=0, sticky="w", pady=7, padx=(0, 14))
            ctk.CTkLabel(box, text=t, text_color=MUTED, font=ctk.CTkFont(size=13)).pack(side="left")
            if key:
                info_icon(box, HELP[key]).pack(side="left", padx=(4, 0))

        # (where the 3D movies are saved: 📤 Output at the top of the tab)

        label(1, "3D format", "format")
        from .config import FORMATS
        self.format_var = ctk.StringVar(value=FORMATS.get(s.output_format, FORMATS["full_sbs"])[0])
        fmt_row = ctk.CTkFrame(f, fg_color="transparent")
        fmt_row.grid(row=1, column=1, sticky="w")
        ctk.CTkOptionMenu(fmt_row, values=[v[0] for v in FORMATS.values()], variable=self.format_var, height=32,
                          width=330, corner_radius=8, fg_color=CARD_2, button_color=BORDER,
                          button_hover_color=ACCENT, dynamic_resizing=False,
                          command=lambda v: self._fmt_note()).pack(side="left")
        self.fmt_size = ctk.CTkLabel(fmt_row, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.fmt_size.pack(side="left", padx=8)
        self.after(200, self._fmt_note)
        label(2, "Depth model", "model")
        self.model_var = ctk.StringVar(value=s.model)
        self.model_menu = ctk.CTkOptionMenu(f, values=self._model_values(), variable=self.model_var, height=32,
                                            corner_radius=8, fg_color=CARD_2, button_color=BORDER,
                                            button_hover_color=ACCENT, width=300, dynamic_resizing=False)
        self.model_menu.grid(row=2, column=1, sticky="w")
        ctk.CTkButton(f, text="🧠 Models & blending…", width=150, height=32, corner_radius=8,
                      fg_color=CARD_2, hover_color=ACCENT, command=self._open_models).grid(
            row=2, column=1, sticky="e")
        self.rec_lbl = ctk.CTkLabel(f, text="★ Detecting the best model for your GPU…", text_color=GOOD,
                                    font=ctk.CTkFont(size=11), cursor="hand2")
        self.rec_lbl.grid(row=6, column=1, sticky="w")
        self.rec_lbl.bind("<Button-1>", lambda e: self._apply_recommended())
        label(3, "File type", "container")
        self.container_var = ctk.StringVar(value=s.container.upper())
        ctk.CTkSegmentedButton(f, values=["MKV", "MP4"], variable=self.container_var,
                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
                               height=32).grid(row=3, column=1, sticky="w")
        label(4, "File size", "size")
        self.size_var = ctk.DoubleVar(value=min(max(s.target_size_gb, MIN_SIZE_GB), MAX_SIZE_GB))
        self.auto_size_var = ctk.BooleanVar(value=bool(self.settings_extra.get("auto_size_3d", True)))
        from .size_gui import SizeSlider
        self.size_ui = SizeSlider(f, self.size_var, self.auto_size_var, ACCENT, MIN_SIZE_GB, MAX_SIZE_GB,
                                  on_auto=lambda on: self.settings_extra.__setitem__("auto_size_3d", bool(on)))
        self.size_ui.grid(row=4, column=1, sticky="ew")
        self.size_lbl = self.size_ui.val
        ctk.CTkLabel(f, text=f"Every movie is saved between {MIN_SIZE_GB:.1f} GB and {MAX_SIZE_GB:.0f} GB - with 🤖 Auto "
                             "size at its own recommended size (▼).",
                     text_color=MUTED, font=ctk.CTkFont(size=11)).grid(row=5, column=1, sticky="w")
        # 🎨 auto colour correction before the 3D conversion (same presets as every tab)
        from .colorfix import HELP as CFIX_HELP, names as cfix_names
        cl = ctk.CTkFrame(f, fg_color="transparent")
        cl.grid(row=7, column=0, sticky="w", pady=(8, 0))
        ctk.CTkLabel(cl, text="🎨 Auto colour correction", text_color=MUTED,
                     font=ctk.CTkFont(size=13)).pack(side="left")
        info_icon(cl, CFIX_HELP).pack(side="left", padx=(4, 0))
        cf = ctk.CTkFrame(f, fg_color="transparent")
        cf.grid(row=7, column=1, sticky="w", pady=(8, 0))
        cv = getattr(s, "color_fix", "Off")
        self.cfix_var = ctk.StringVar(value=cv if cv in cfix_names() else "Off")
        ctk.CTkOptionMenu(cf, values=cfix_names(), variable=self.cfix_var, width=220, fg_color=CARD_2,
                          button_color=ACCENT, button_hover_color=ACCENT_HOVER).pack(side="left")
        ctk.CTkButton(cf, text="🔍 Suggest for this video", width=170, fg_color=CARD_2, hover_color=ACCENT,
                      command=self._cfix_auto).pack(side="left", padx=(8, 0))

        # ---- advanced (collapsible)
        self.adv_open = False
        adv_card = Card(left)
        adv_card.pack(fill="x", pady=(0, 14))
        self.advanced(adv_card)                         # 🧑 Beginner: hidden
        adv_row = ctk.CTkFrame(adv_card, fg_color="transparent")
        adv_row.pack(fill="x", padx=8, pady=6)
        from .recommend import button as rec_button
        self.rec_btn = rec_button(adv_row, self, "3d", app=self, side="right", padx=(6, 4))
        self.adv_btn = ctk.CTkButton(adv_row, text="▸  ＋  Fine-tune (optional) – advanced settings", anchor="w", height=40,
                                     fg_color="transparent", hover_color=CARD_2, text_color=TEXT,
                                     font=ctk.CTkFont(size=14, weight="bold"), command=self._toggle_adv)
        self.adv_btn.pack(side="left", fill="x", expand=True)
        self.adv = ctk.CTkFrame(adv_card, fg_color="transparent")
        a = self.adv
        a.grid_columnconfigure(1, weight=1)

        def alabel(r, t, key=None):
            box = ctk.CTkFrame(a, fg_color="transparent")
            box.grid(row=r, column=0, sticky="w", pady=6, padx=(18, 14))
            ctk.CTkLabel(box, text=t, text_color=MUTED, font=ctk.CTkFont(size=13)).pack(side="left")
            if key:
                info_icon(box, HELP[key]).pack(side="left", padx=(4, 0))

        alabel(0, "Effect strength", "strength")
        self.strength_var = ctk.DoubleVar(value=s.strength)
        srow = ctk.CTkFrame(a, fg_color="transparent")
        srow.grid(row=0, column=1, sticky="ew", padx=(0, 18))
        self.strength_lbl = ctk.CTkLabel(srow, text=f"{s.strength:.0%}", width=48, text_color=TEXT)
        ctk.CTkSlider(srow, from_=0.5, to=1.5, number_of_steps=20, variable=self.strength_var,
                      button_color=ACCENT, progress_color=ACCENT,
                      command=lambda v: self.strength_lbl.configure(text=f"{v:.0%}")).pack(
            side="left", fill="x", expand=True)
        self.strength_lbl.pack(side="left", padx=(8, 0))

        alabel(1, "Graphics card", "device")
        dev_names = list(DEVICES.keys())
        cur_dev = next((k for k, v in DEVICES.items() if v == s.device), dev_names[0])
        self.device_var = ctk.StringVar(value=cur_dev)
        ctk.CTkOptionMenu(a, values=dev_names, variable=self.device_var, height=30, fg_color=CARD_2,
                          button_color=BORDER, button_hover_color=ACCENT,
                          command=lambda v: self._detect_gpu()).grid(row=1, column=1, sticky="w")
        alabel(2, "Encoder", "encoder")
        self.encoder_var = ctk.StringVar(value=s.encoder)
        ctk.CTkOptionMenu(a, values=["auto", "av1_nvenc", "hevc_nvenc", "h264_nvenc", "av1_amf", "hevc_amf", "h264_amf",
                                  "av1_qsv", "hevc_qsv", "libsvtav1",
                                  "libx265", "libx264"],
                          variable=self.encoder_var, height=30, fg_color=CARD_2, button_color=BORDER,
                          button_hover_color=ACCENT).grid(row=2, column=1, sticky="w")
        alabel(3, "Depth detail", "depthres")
        self.depthres_var = ctk.StringVar(value=str(s.depth_resolution or "Auto"))
        ctk.CTkSegmentedButton(a, values=["Auto", "392", "518", "700"], variable=self.depthres_var,
                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER).grid(
            row=3, column=1, sticky="w")
        alabel(4, "GPU batch size", "batch")
        self.batch_var = ctk.StringVar(value=str(s.batch_size or "Auto"))
        ctk.CTkSegmentedButton(a, values=["Auto", "1", "2", "4", "8"], variable=self.batch_var,
                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER).grid(
            row=4, column=1, sticky="w")
        self.float_var = ctk.BooleanVar(value=s.floating_window)
        self.swap_var = ctk.BooleanVar(value=s.swap_eyes)
        self.keep_var = ctk.BooleanVar(value=s.keep_temp)
        sw = ctk.CTkFrame(a, fg_color="transparent")
        sw.grid(row=5, column=0, columnspan=2, sticky="w", padx=18, pady=(8, 14))
        self.subs3d_var = ctk.BooleanVar(value=getattr(s, "subs_3d", True))
        self.vr_var = ctk.BooleanVar(value=getattr(s, "vr_naming", False))
        self.occ_var = ctk.BooleanVar(value=getattr(s, "occlusion_fill", True))
        self.studio_var = ctk.BooleanVar(value=getattr(s, "studio3d", True))
        self.aipaint_var = ctk.BooleanVar(value=getattr(s, "ai_paint", True))
        self.softedge_var = ctk.BooleanVar(value=getattr(s, "soft_edges", True))
        self.fastdepth_var = ctk.BooleanVar(value=getattr(s, "fast_depth", False))
        self.cinepop_var = ctk.BooleanVar(value=float(getattr(s, "cine_pop", 0.0)) > 0)
        self.repair3d_var = ctk.BooleanVar(value=getattr(s, "repair_3d", True))
        for t, v, key in (("🩺 Check & repair the finished 3D movie (before it is saved)", self.repair3d_var,
                           "repair3d"),
                          ("🎬 Studio 3D (roto -> depth per object -> painting, auto-corrected)", self.studio_var,
                           "studio3d"),
                          ("   🖌 AI painting of revealed areas", self.aipaint_var, "aipaint"),
                          ("   🪶 Soft edges (hair, smoke, glass)", self.softedge_var, "softedges"),
                          ("⚡ Fast depth (slow models only on key frames)", self.fastdepth_var, "fastdepth"),
                          ("Clean 3D edges (fill revealed background)", self.occ_var, "occlusion"),
                          ("🎬 Cinematic pop-out moments (subject out of the screen)", self.cinepop_var, "cinepop"),
                          ("3D subtitles (placed in front of the picture, MKV)", self.subs3d_var, "subs3d"),
                          ("VR headset ready (Quest / Vision Pro player apps)", self.vr_var, "vr"),
                          ("Floating window (edge comfort)", self.float_var, "floating"),
                          ("Swap left/right eyes", self.swap_var, "swap"),
                          ("Keep temp files", self.keep_var, "keep")):
            r_ = ctk.CTkFrame(sw, fg_color="transparent")
            r_.pack(anchor="w", pady=3)
            ctk.CTkSwitch(r_, text=t, variable=v, progress_color=ACCENT).pack(side="left")
            info_icon(r_, HELP[key]).pack(side="left", padx=4)
        hs = ctk.CTkFrame(sw, fg_color="transparent")
        hs.pack(anchor="w", pady=(8, 2))
        ctk.CTkLabel(hs, text="🥽 Set up for:", text_color=MUTED).pack(side="left")
        for name in ("Meta Quest", "Apple Vision Pro", "3D TV / projector"):
            ctk.CTkButton(hs, text=name, width=118, height=28, fg_color=CARD_2, hover_color=ACCENT,
                          command=lambda n=name: self._headset_preset(n)).pack(side="left", padx=(6, 0))
        info_icon(hs, "One click sets the 3D layout, file type and player tag for that screen:\n"
                      "• Meta Quest: Full SBS, MP4 with the 3D flag and the _LR tag - Skybox, DeoVR, Moon Player and "
                      "HereSphere open it in 3D by themselves.\n"
                      "• Apple Vision Pro: the same, for player apps such as Moon Player or Reality Player (Apple's "
                      "own MV-HEVC spatial format can't be written with the free Windows tools).\n"
                      "• 3D TV / projector: Half SBS in MKV, the layout 3D TVs switch to with their 3D button.").pack(
            side="left", padx=4)
        self._build_manual(a, row=6)
        tmp = ctk.CTkFrame(a, fg_color="transparent")
        tmp.grid(row=8, column=0, columnspan=2, sticky="w", padx=18, pady=(4, 14))
        self.temp_btn = ctk.CTkButton(tmp, text="🧹 Clear temporary files", width=190, height=30, fg_color=CARD_2,
                                      hover_color=BAD, command=self._clear_temp)
        self.temp_btn.pack(side="left")
        self.temp_lbl = ctk.CTkLabel(tmp, text="", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.temp_lbl.pack(side="left", padx=8)
        self.after(1500, self._update_temp)
        self._build_trt(a, row=13)
        self._build_multimodel(a, row=9)
        self._build_depth_filters(a, row=11)

        # ---- right: preview
        pv = Card(right, "Live preview")
        pv.pack(fill="both", expand=True, pady=(0, 14))
        self.pv_badge = ctk.CTkLabel(pv.head, text="  BEFORE  ", corner_radius=10, fg_color=CARD_2,
                                     text_color=MUTED, height=24, font=ctk.CTkFont(size=11, weight="bold"))
        self.pv_badge.pack(side="left", padx=10)
        self.pv_caption = ctk.CTkLabel(pv.head, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.pv_caption.pack(side="left")
        self._last_pair = None
        ctk.CTkSegmentedButton(pv.head, values=["3D frame", "Anaglyph", "Original"],
                               variable=self.preview_mode, command=lambda v: self._show_preview(),
                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER).pack(side="right")
        self.preview_label = ctk.CTkLabel(
            pv, text="Add a movie, pick a moment and press “Preview”\n"
                     "3D frame = the SBS / Over-Under picture your 3D TV, projector or VR headset shows\n"
                     "(watch it with polarized 3D glasses) · Anaglyph = quick depth check on a normal monitor",
            text_color=MUTED, fg_color="#0a0c10", corner_radius=12, font=ctk.CTkFont(size=13))
        self.preview_label.pack(fill="both", expand=True, padx=18, pady=(4, 10))
        self.preview_label.bind("<Configure>", lambda e: self._show_preview())
        self.preview_label.bind("<Double-Button-1>", lambda e: self._open_compare())
        prow = ctk.CTkFrame(pv, fg_color="transparent")
        prow.pack(fill="x", padx=18, pady=(0, 16))
        self.time_var = ctk.DoubleVar(value=0.25)
        self.time_lbl = ctk.CTkLabel(prow, text="25%", width=60, text_color=MUTED)
        ctk.CTkLabel(prow, text="Moment", text_color=MUTED).pack(side="left", padx=(0, 8))
        ctk.CTkSlider(prow, from_=0, to=1, variable=self.time_var, button_color=ACCENT,
                      progress_color=ACCENT,
                      command=lambda v: self.time_lbl.configure(text=f"{v:.0%}")).pack(
            side="left", fill="x", expand=True)
        self.time_lbl.pack(side="left", padx=8)
        ctk.CTkButton(prow, text="⛶", width=40, height=34, corner_radius=10, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, font=ctk.CTkFont(size=16),
                      command=self._open_compare).pack(side="right", padx=(6, 0))
        ctk.CTkButton(prow, text="✓ Result", width=80, height=34, corner_radius=10, fg_color=CARD_2,
                      hover_color=BORDER, command=lambda: self._show_result()).pack(side="right", padx=(6, 0))
        self.preview_btn = ctk.CTkButton(prow, text="👁  Preview", width=110, height=34, corner_radius=10,
                                         fg_color=CARD_2, hover_color=BORDER,
                                         font=ctk.CTkFont(size=13, weight="bold"), command=self._preview)
        self.preview_btn.pack(side="left")
        self.live_var = ctk.BooleanVar(value=self.settings_extra.get("live_preview", True))
        ctk.CTkSwitch(prow, text="Live", width=60, variable=self.live_var, progress_color=ACCENT,
                      command=self._live_toggle).pack(side="left", padx=(10, 0))
        from .livepreview import LivePreview, fingerprint
        self.live = LivePreview(
            self, lambda: fingerprint(self._collect(), self.rows[0].path, self.time_var.get()) if self.rows else None,
            lambda: self._preview(quiet=True), self.preview_btn, lambda: bool(self.live_var.get()))

        # ---- right: progress
        pr = Card(right)
        pr.pack(fill="x")
        top = ctk.CTkFrame(pr, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(16, 6))
        self.stage_lbl = ctk.CTkLabel(top, text="Ready", text_color=TEXT,
                                      font=ctk.CTkFont(size=15, weight="bold"))
        self.stage_lbl.pack(side="left")
        self.pct_lbl = ctk.CTkLabel(top, text="", text_color=ACCENT,
                                    font=ctk.CTkFont(size=15, weight="bold"))
        self.pct_lbl.pack(side="right")
        self.bar = ctk.CTkProgressBar(pr, height=12, corner_radius=6, progress_color=ACCENT, fg_color=CARD_2)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=18)
        stats = ctk.CTkFrame(pr, fg_color="transparent")
        stats.pack(fill="x", padx=18, pady=(8, 4))
        self.stat_labels = {}
        for k, t in (("speed", "Average FPS"), ("eta", "Time left"), ("frames", "Frames"), ("job", "Movie")):
            box = ctk.CTkFrame(stats, fg_color=CARD_2, corner_radius=10)
            box.pack(side="left", fill="x", expand=True, padx=(0, 8) if k != "job" else 0)
            ctk.CTkLabel(box, text=t, text_color=MUTED, font=ctk.CTkFont(size=11)).pack(pady=(6, 0))
            lbl = ctk.CTkLabel(box, text="–", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold"))
            lbl.pack(pady=(0, 6))
            self.stat_labels[k] = lbl
        self.after(500, self._update_space)

        from .ops_panel import OpsPanel
        self.ops = OpsPanel(pr, ACCENT)
        self.ops.pack(fill="x", padx=18, pady=(8, 0))

        self.optimal_btn = ctk.CTkButton(pr, text="🏆  Optimal 3D Auto 1 Click", height=44, corner_radius=12,
                                         fg_color="#b45309", hover_color="#92400e",
                                         font=ctk.CTkFont(size=15, weight="bold"), command=self._optimal_3d)
        self.optimal_btn.pack(fill="x", padx=18, pady=(10, 0))
        Tooltip(self.optimal_btn, OPTIMAL_TIP)
        actions = ctk.CTkFrame(pr, fg_color="transparent")
        actions.pack(fill="x", padx=18, pady=(10, 8))
        self.start_btn = ctk.CTkButton(actions, text="▶   Convert to 3D", height=48, corner_radius=12,
                                       fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                       font=ctk.CTkFont(size=16, weight="bold"), command=self._start_full)
        self.start_btn.pack(side="left", fill="x", expand=True)
        self.test_mode = False
        self.test_btn = ctk.CTkButton(actions, text="🧪 Test 30 s", width=110, height=48, corner_radius=12,
                                      fg_color=CARD_2, hover_color=ACCENT, command=self._quick_test)
        self.test_btn.pack(side="left", padx=(8, 0))
        rb = ctk.CTkButton(actions, text="📋", width=48, height=48, corner_radius=12, fg_color=CARD_2,
                           hover_color=ACCENT, command=self.open_recipes)
        rb.pack(side="left", padx=(8, 0))
        Tooltip(rb, "📋 Recipes: save these 3D settings under a name, ▶ start with one, export / import them.")
        Tooltip(self.test_btn, "Quick test: converts only 30 seconds from the middle of each movie with the "
                               "current settings and saves it with (TEST) in the name. Check the 3D on your "
                               "TV in a couple of minutes before converting the whole film.")
        self.stop_btn = ctk.CTkButton(actions, text="■  Stop", width=100, height=48, corner_radius=12,
                                      fg_color=CARD_2, hover_color=BAD, state="disabled",
                                      font=ctk.CTkFont(size=14, weight="bold"), command=self._stop)
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.log_open = False
        self.log_btn = ctk.CTkButton(pr, text="▸ Show details", height=24, fg_color="transparent",
                                     hover_color=CARD_2, text_color=MUTED, anchor="w",
                                     command=self._toggle_log)
        self.log_btn.pack(fill="x", padx=12, pady=(0, 8))
        self.log_box = ctk.CTkTextbox(pr, height=140, fg_color="#0a0c10", corner_radius=10,
                                      text_color="#b6bccd", font=ctk.CTkFont(family="Consolas", size=12))
        self.log_box.configure(state="disabled")

        self.footer = ctk.CTkLabel(self, text=f"v{APP_VERSION}  •  Stopped jobs resume where they left off  •  "
                                "Created by Michael Curkendall  •  NVIDIA & AMD auto-tuned", text_color="#4b5163",
                     font=ctk.CTkFont(size=11))
        self.footer.pack(pady=(4, 8))

    # ------------------------------------------------------------ UI actions
    def _toggle_adv(self):
        self.adv_open = not self.adv_open
        if self.adv_open:
            self.adv.pack(fill="x", pady=(0, 6))
            self.adv_btn.configure(text="▾  ＋  Fine-tune (optional) – advanced settings")
        else:
            self.adv.pack_forget()
            self.adv_btn.configure(text="▸  ＋  Fine-tune (optional) – advanced settings")

    def _toggle_log(self):
        self.log_open = not self.log_open
        if self.log_open:
            self.log_box.pack(fill="x", padx=18, pady=(0, 16))
            self.log_btn.configure(text="▾ Hide details")
        else:
            self.log_box.pack_forget()
            self.log_btn.configure(text="▸ Show details")

    def _select_preset(self, key):
        self.current_preset = key
        for k, c in self.preset_cards.items():
            c.set_selected(k == key)
        self.start_btn.configure(fg_color=PRESET_COLORS[key])

    def _add_paths(self, paths):
        if getattr(self, "_adding_paths", False):     # a folder's videos: the outer call asks once
            return self._add_paths_now(paths)
        before = len(self.rows)
        self._adding_paths = True
        try:
            self._add_paths_now(paths)
        finally:
            self._adding_paths = False
        if len(self.rows) > before:                    # 📁 new videos: ask where the finished ones go
            self._save_confirmed = False
            videos = [r.path for r in self.rows[before:]]
            self.after(150, lambda: self._ask_save_folder(videos))

    def _ask_save_folder(self, videos=None):
        """📁 Popup: where should the finished 3D movie(s) be saved? Shown once per add, before processing."""
        if getattr(self, "_asking_save", False):
            return
        videos = videos or [r.path for r in self.rows if not row_done(r)] or [r.path for r in self.rows]
        if not videos:
            return
        from . import save_prompt
        from .engines import LETTERS
        self._asking_save = True
        try:
            folder = save_prompt.ask(self, save_prompt.TAB_NAMES["3d"], self.output_dir.get(), videos,
                                     LETTERS["3d"])
        finally:
            self._asking_save = False
        self.output_dir.set(folder)
        self.settings_extra["output_dir"] = folder
        self._save_confirmed = True
        self._log("📁 Finished 3D movies will be saved to: " + (folder or "the same folder as each original video"))

    def _confirm_save_folder(self):
        if self.rows and not getattr(self, "_save_confirmed", True):
            self._ask_save_folder()

    def _add_paths_now(self, paths):
        existing = {r.path for r in self.rows}
        for p in paths:
            p = p.strip("{}")
            if os.path.isdir(p):
                for name in sorted(os.listdir(p)):
                    if name.lower().endswith(VIDEO_EXT):
                        self._add_paths([os.path.join(p, name)])
                continue
            if p.lower().endswith(VIDEO_EXT) and p not in existing:
                row = QueueRow(self.queue_box, p, self._remove_row, on_scenes=self._open_scenes)
                row.pack(fill="x", pady=3)
                self.rows.append(row)
                existing.add(p)
                if self.automatic_settings_var.get() and self.settings_extra.get("smart_auto", True):
                    self.after(300, lambda r=row: self._smart3d([r], auto=True))
        self.drop_hint.pack_forget() if self.rows else self.drop_hint.pack(fill="x")

    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Choose movies", filetypes=[("Videos", " ".join("*" + e for e in VIDEO_EXT)), ("All", "*.*")])
        if paths:
            self._add_paths(list(paths))

    def _on_drop(self, event):
        """A movie dropped anywhere on the window: 🏁 'What should happen with it?' (➕ this tab is the first
        choice). Dropped on a tab's own list it is simply added there."""
        paths = list(self.tk.splitlist(event.data))
        if paths:
            self.open_start_screen(paths)

    # ------------------------------------------------------------ pages / tools
    def get_page(self, key):
        if key not in self.pages:
            if key == "color":
                from .video_colorizer_tab import VideoColorizerPage as P
            elif key == "restore":
                from .tools_gui import RestorePage as P
            elif key == "allinone":
                from .tools_gui import AllInOnePage as P
            elif key == "audio":
                from .audio_gui import AudioPage as P
            elif key == "help":
                from .help_gui import HelpPage as P
            else:
                from .tools_gui import UpscalePage as P
            self.pages[key] = P(self, self)
        return self.pages[key]

    def current_page(self):
        for p in self.pages.values():
            if p.winfo_ismapped():
                return p
        return None

    def current_page_key(self):
        for k, p in self.pages.items():
            try:
                if p.winfo_ismapped():
                    return k
            except Exception:
                pass
        return "3d"

    # ------------------------------------------------------------ 🧑 Beginner / 🛠 Advanced
    def advanced(self, *widgets):
        """Mark expert widgets: hidden in 🧑 Beginner mode (welcome.Modes)."""
        try:
            self._modes.mark(*widgets)
        except Exception:
            pass

    def set_mode(self, mode):
        mode = "beginner" if str(mode).lower().startswith(("b", "🧑")) else "advanced"
        try:
            self._modes.set(mode)
            self.settings_extra["mode"] = mode
            if getattr(self, "mode_btn", None) is not None:
                self.mode_btn.set("🧑 Beginner" if mode == "beginner" else "🛠 Advanced")
        except Exception:
            pass

    def open_start_screen(self, paths=None, first=False):
        from .welcome import StartScreen
        return StartScreen(self, paths, first=first)

    def show_page(self, key):
        for p in self.pages.values():
            p.pack_forget()
        self.page3d.pack_forget()
        target = self.page3d if key == "3d" else self.get_page(key)
        target.pack(fill="both", expand=True, padx=24, pady=(4, 0), before=self.footer)
        self.page_var.set(PAGE_LABELS[key])
        self.settings_extra["last_tab"] = key
        if hasattr(target, "on_open"):              # e.g. Colorize: 🤖 Claude Colorizer AI switched on
            try:
                target.on_open()
            except Exception:
                pass
        self._paint_tabs(key)

    def _speed_checks(self):
        """⚡ Once: temporary files on the fastest internal drive (if you haven't chosen one and nothing waits to
        be resumed). Every start: is the NVIDIA driver new enough for the AI engine?"""
        def work():
            from . import speedups
            try:
                note = speedups.driver_note()
                if note:
                    self._log(note)
                    self.ui.put(lambda: messagebox.showinfo(APP_NAME, note))
            except Exception:       # noqa
                pass
            ex = self.settings_extra
            if ex.get("work_dir") or ex.get("work_dir_auto_v1"):
                return
            try:
                cur = FOLDERS["temp"]
                if os.path.isdir(cur) and any(os.scandir(cur)):
                    return                      # a stopped job waits there - don't move its files
                best, rates = speedups.pick_work_drive(cur, log=self._log)
                ex["work_dir_auto_v1"] = True
                if rates:
                    self._log("⚡ Drive speed for temporary files: " +
                              ", ".join(f"{d} {v} MB/s" for d, v in rates.items()))
                if best:
                    def apply():
                        if self.busy_tool():
                            return
                        if self._apply_work_dir(best):
                            ex["work_dir"] = best
                            self._log(f"⚡ Temporary files now go to the fastest drive: {best} "
                                      "(change it under Advanced → 📂 Work folder).")
                        self._save_settings()
                    self.ui.put(apply)
                else:
                    self.ui.put(self._save_settings)
            except Exception:       # noqa
                pass
        threading.Thread(target=work, daemon=True, name="speed-checks").start()

    def _start_guard(self):
        from .safety_guard import GUARD
        GUARD.start(log=self._log)
        self._guard_tick()

    def _guard_tick(self):
        from .safety_guard import GUARD
        try:
            txt = GUARD.badge()
            self.guard_badge.configure(text=txt, fg_color=BAD if GUARD.reason and GUARD.enabled else CARD_2)
        except Exception:
            pass
        self.after(3000, self._guard_tick)

    def fix_area_window(self, video=None, ask=None):
        """🖌 Choose any video, then mark the areas whose colours look wrong (✨ Auto or 🎚 Manual)."""
        if video is None:
            if ask is None:
                from tkinter import filedialog
                ask = lambda: filedialog.askopenfilename(          # noqa: E731
                    title="Video whose colours you want to fix in an area",
                    filetypes=[("Videos", "*.mp4 *.mkv *.mov *.avi *.m2ts *.ts *.webm"), ("All files", "*.*")])
            video = ask()
        if not video:
            return None
        from .area_fix_gui import AreaFixWindow
        try:
            model = getattr(self.get_page("color").collect(), "model", "")
        except Exception:       # noqa
            model = ""
        return AreaFixWindow(self, video, log=self._log, model=model)

    def low_power_window(self):
        """☰ Tools → 🔋 Low-power mode: cooler and quieter (about 30 % slower while it is on)."""
        from .safety_guard import GUARD, LOW_POWER_MODES
        w = ctk.CTkToplevel(self)
        w.title("🔋 Low-power mode")
        w.geometry("560x330")
        ctk.CTkLabel(w, text="🔋 Low-power mode - cooler and quieter", font=ctk.CTkFont(size=17, weight="bold")).pack(
            anchor="w", padx=18, pady=(14, 4))
        ctk.CTkLabel(w, wraplength=520, justify="left", text=(
            "Jobs rest a little between steps (about 30 % less heat and fan noise, about 30 % slower) and pause "
            "for heat 8 °C sooner. Good for laptops, and at night in a bedroom. Auto: on battery and from 11 PM to "
            "7 AM.")).pack(anchor="w", padx=18)
        var = ctk.StringVar(value=GUARD.low_power)

        def pick():
            GUARD.low_power = var.get()
            self.settings_extra["low_power"] = var.get()
            self._save_settings()
            self._log(f"🔋 Low-power mode: {var.get()}.")
        for m in LOW_POWER_MODES:
            ctk.CTkRadioButton(w, text=m, variable=var, value=m, command=pick).pack(anchor="w", padx=24, pady=4)
        return w

    def _toggle_guard(self):
        from .safety_guard import GUARD
        if GUARD.enabled:
            if not messagebox.askyesno(APP_NAME, "Switch the 🛡 hardware safety guard OFF?\n\nJobs then keep running "
                                                 "even if the graphics card gets very hot or memory runs out."):
                return
        GUARD.enabled = not GUARD.enabled
        self.settings_extra["safety_guard"] = GUARD.enabled
        self._save_settings()
        self._log("🛡 Hardware safety guard " + ("on." if GUARD.enabled else "off."))
        self._guard_tick()

    def _finish_pending_deletes(self):
        def work():
            try:
                from .diskspace import finish_pending
                finish_pending(log=self._log)
            except Exception:       # noqa
                pass
        threading.Thread(target=work, daemon=True).start()

    def _learn_examples(self):
        """Every time the program starts, Claude Colorizer AI learns from ALL photos in the People and Objects
        folders - in the background, so the program can be used meanwhile. A colorizing job started before it is
        finished waits for it."""
        def work():
            try:
                from .claude_color import example_photos, learned_examples
                people, objects = example_photos()
                if not (people or objects):
                    return
                x = learned_examples(log=self._log)
                self._log(f"🤖 Claude Colorizer AI is ready: learned from {x.photos[0]} people and {x.photos[1]} "
                          "object and place photos.")
            except Exception as e:      # noqa
                self._log(f"🤖 Claude Colorizer AI will learn from the example photos when colorizing starts "
                          f"({type(e).__name__}).")
        threading.Thread(target=work, daemon=True, name="learn-examples").start()

    def _paint_tabs(self, key):
        """The open tab is filled with its own colour; the others get a coloured outline."""
        for k, b in getattr(self, "tab_btns", {}).items():
            col = TAB_COLORS.get(k, ACCENT)
            try:
                if k == key:
                    b.configure(fg_color=col, hover_color=col, border_color=col, text_color="#ffffff")
                else:
                    b.configure(fg_color=CARD_2, hover_color=BORDER, border_color=col, text_color=TEXT)
            except Exception:
                pass

    def _open_repair(self):
        """🛠 Repair one or more broken video files (in the background; results in the log)."""
        paths = filedialog.askopenfilenames(title="🛠 Choose the broken video file(s) to repair",
                                            filetypes=[("Videos", "*.mp4 *.mkv *.avi *.mov *.ts *.m2ts *.vob *.wmv "
                                                                  "*.flv *.mpg *.mpeg *.m4v *.webm"), ("All", "*.*")])
        if not paths:
            return
        if getattr(self, "_repairing", False):
            messagebox.showinfo(APP_NAME, "A repair is already running - please wait for it to finish.")
            return
        self._repairing = True
        self._log(f"🛠 Repairing {len(paths)} file(s)...")

        def work():
            from .repair import repair
            done, bad = [], []
            for p in paths:
                try:
                    done.append(repair(p, log=lambda m: self.ui.put(lambda m=m: self._log(m))))
                except Exception as e:      # noqa
                    bad.append(f"{os.path.basename(p)}: {e}")
                    self.ui.put(lambda e=e, p=p: self._log(f"✕ {os.path.basename(p)}: {e}"))

            def finish():
                self._repairing = False
                msg = ""
                if done:
                    msg += "Repaired:\n" + "\n".join("  " + x for x in done)
                if bad:
                    msg += ("\n\n" if msg else "") + "Could not repair:\n" + "\n".join("  " + x for x in bad)
                (messagebox.showinfo if done else messagebox.showerror)(APP_NAME, msg or "Nothing was repaired.")
            self.ui.put(finish)
        threading.Thread(target=work, daemon=True).start()

    def _headset_preset(self, name):
        """🥽 Layout + file type + player tag for one kind of 3D screen."""
        fmt, cont, vr = {"Meta Quest": ("full_sbs", "MP4", True), "Apple Vision Pro": ("full_sbs", "MP4", True),
                         "3D TV / projector": ("half_sbs", "MKV", False)}[name]
        self.format_var.set(FORMATS[fmt][0])
        self.container_var.set(cont)
        self.vr_var.set(vr)
        self._log(f"🥽 Set up for {name}: {FORMATS[fmt][0]}, {cont}" + (", 3D flag + player tag" if vr else ""))
        try:
            self._save_settings()
        except Exception:
            pass

    def job_finished(self):
        """⏻ A job ended normally: sleep / shut down if chosen and nothing else is still running."""
        from .jobqueue import AFTER, after_queue, cancel_shutdown
        action = self.when_done.get() if hasattr(self, "when_done") else AFTER[0]
        if action == AFTER[0]:
            return
        if self.busy_tool():
            self._log(f"⏻ {action} waits - another job is still running.")
            return
        self.when_done.set(AFTER[0])                    # once only
        try:
            self._when_done_menu.set("When finished: " + AFTER[0])
        except Exception:
            pass
        if action == AFTER[2]:
            after_queue(action, log=self._log)          # Windows' own 2-minute countdown
            if messagebox.askyesno(APP_NAME, "Everything is finished. The PC shuts down in 2 minutes.\n\n"
                                             "Cancel the shutdown?"):
                cancel_shutdown()
                self._log("⏻ Shutdown cancelled.")
        else:
            self._log("⏻ Everything is finished - the PC goes to sleep in 30 seconds.")
            self.after(30_000, lambda: after_queue(action, log=self._log))

    def busy_tool(self, pause_web=False):
        """What is using the graphics card now (None = nothing). pause_web=True (a video job is starting):
        🌐 learning from the web is paused for it - it starts again by itself when nothing is running."""
        try:                                            # ⚡ Test & tune: nothing else starts until it has finished
            from .pctune_gui import BUSY as _TUNE, running as _tuning
            if _tuning(self):
                return _TUNE
        except Exception:
            pass
        if self.worker and self.worker.is_alive():
            return "The 3D conversion"
        qw = getattr(self, "_queue_win", None)
        try:
            if qw is not None and qw.winfo_exists() and qw.worker and qw.worker.is_alive():
                return "The overnight queue"
        except Exception:
            pass
        for k, p in self.pages.items():
            if p.worker and p.worker.is_alive():
                if getattr(p, "_web_running", False):          # 🌐 learning from the web
                    if pause_web:
                        self.pause_web_learning()
                        continue
                    return "Learning from the web (🎨 AI Photos)"
                return " ".join(PAGE_LABELS[k].split(" ")[1:]) or k
        ft = getattr(self, "_ft_thread", None)
        if ft is not None and ft.is_alive():
            return "The 🌙 fine-tuning (stop it with ■ on the 🎨 Colorize tab)"
        wt = getattr(getattr(self, "_watcher", None), "thread", None)
        if isinstance(wt, threading.Thread) and wt.is_alive():
            return "The 📁 watch folder"
        fsw = getattr(getattr(self, "_final_step", None), "worker", None)
        if isinstance(fsw, threading.Thread) and fsw.is_alive():
            return "The 📦 final step"
        cp = self.pages.get("color")                   # ✨ Auto colorize between its steps (e.g. waiting for you)
        if cp is not None and getattr(getattr(cp, "auto", None), "running", False) \
                and not getattr(cp, "_auto_inside", False):     # (its own step 8 job may start)
            return "Automatic colorizing"
        return None

    def send_to(self, tool, paths):
        """Hand finished videos to another tool and guide the user through it."""
        from .jobpage import CoachDialog
        paths = [p for p in paths if p and os.path.exists(p)]
        if not paths:
            return
        if tool == "3d":
            self._add_paths(paths)
            start = self._start
        else:
            page = self.get_page(tool)
            page.add_paths(paths)
            start = page.start
        self.show_page(tool)
        self.after(250, lambda: CoachDialog(self, tool, len(paths), start))

    def tool_ops(self, tool):
        """Expected operations of a tool (for the progress panel)."""
        return {"3d": ["Analysing", "Converting", "Finishing"], "color": ["Colorizing", "Finishing"],
                "restore": ["Restoring", "Finishing"], "upscale": ["Upscaling", "Finishing"],
                "audio": ["Restoring audio", "Upmixing", "Levelling loudness", "Finishing"]}.get(tool, [])

    def _speed_optimized_changed(self, *_):
        self.settings_extra["speed_optimized"] = bool(self.speed_optimized_var.get())
        self._save_settings()

    def tool_settings(self, tool):
        """Current settings of a tool page (called on the UI thread)."""
        if tool == "3d":
            from .speed_profile import apply
            return apply(self._collect(), "3d", self.speed_optimized_var.get())
        s = self.get_page(tool).collect()
        for flag in ("then_3d", "then_colorize"):   # follow-ups are driven by the calling page
            if hasattr(s, flag):
                setattr(s, flag, False)
        from .speed_profile import apply
        return apply(s, tool, self.speed_optimized_var.get())

    def run_tool(self, tool, settings, path, log, progress, stop, out_dir=""):
        """Run one tool on one file (worker thread). Returns the output path."""
        started = time.monotonic()
        if tool == "3d":
            from .pipeline import Converter
            out = self._out_path(path, settings)
            if out_dir:
                out = os.path.join(out_dir, os.path.basename(out))
            engine = Converter(settings, log=log, progress=progress, stop_event=stop)
        else:
            page = self.pages.get(tool) or self.get_page(tool)
            out = page.out_path(path, settings.output_format)
            if out_dir:
                out = os.path.join(out_dir, os.path.basename(out))
            engine = page.engine(settings, log, progress, stop)
        result = engine.convert(path, out)
        result = result if isinstance(result, str) and result else out
        if os.path.isfile(result) and not (stop and stop.is_set()):
            from . import tab_learning_sync
            tab_learning_sync.observe_job(tool, path, settings, time.monotonic() - started,
                                          output=result, app=self, log=log,
                                          components=getattr(engine, "completed_steps", ()))
        return result

    def _remove_row(self, row):
        if self.worker and self.worker.is_alive():
            return
        row.destroy()
        self.rows.remove(row)
        if not self.rows:
            self.drop_hint.pack(fill="x")
        try:
            self.show_recommended_size_3d()
        except Exception:
            pass

    def _clear_queue(self):
        if self.worker and self.worker.is_alive():
            return
        for r in list(self.rows):
            self._remove_row(r)

    def _pick_output(self):
        d = filedialog.askdirectory(title="Choose output folder")
        if d:
            self.output_dir.set(d)

    def _fmt_note(self):
        """Show what the chosen 3D layout does to a 1920x1080 movie."""
        from .config import layout_size
        key = next((k for k, v in FORMATS.items() if v[0] == self.format_var.get()), "full_sbs")
        w, h = layout_size(key, 1920, 1080)
        try:
            self.show_recommended_size_3d()          # 💾 Full SBS needs more than Half SBS
        except Exception:
            pass
        from .config import MULTIVIEW
        if key in MULTIVIEW:
            mv = MULTIVIEW[key]
            self.fmt_size.configure(text=f"{mv['cols'] * mv['rows']} views ({mv['cols']}×{mv['rows']} quilt) → "
                                         f"{w}×{h} · for glasses-free Looking Glass displays")
            return
        lay = "left | right" if not FORMATS[key][2] else "left on top, right below"
        self.fmt_size.configure(text=f"{lay} · 1080p movie → {w}×{h}")

    def _update_space(self):
        folder = self.output_dir.get().strip()
        if not folder:
            self.space_lbl.configure(text="Saved beside each original movie", text_color=MUTED)
            return
        probe = folder
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        try:
            free = shutil.disk_usage(probe).free / 1024 ** 3
            ok = free >= 6
            self.space_lbl.configure(text=f"{free:.0f} GB free" + ("" if ok else "  ⚠ low space"),
                                     text_color=GOOD if ok else BAD)
        except Exception:
            self.space_lbl.configure(text="⚠ folder not available", text_color=BAD)

    def _save_row_to(self, row):
        """Move a finished 3D movie to a location the user picks."""
        src = getattr(row, "out_path", None)
        if not src or not os.path.exists(src):
            messagebox.showerror(APP_NAME, "The converted file could not be found.")
            return
        ext = os.path.splitext(src)[1]
        dest = filedialog.asksaveasfilename(
            title="Save 3D movie as", initialdir=os.path.dirname(src), initialfile=os.path.basename(src),
            defaultextension=ext, filetypes=[("3D movie", "*" + ext), ("All files", "*.*")])
        if not dest or os.path.abspath(dest) == os.path.abspath(src):
            return
        try:
            free = shutil.disk_usage(os.path.dirname(dest)).free
            if free < os.path.getsize(src) + 100 * 1024 ** 2:
                messagebox.showerror(APP_NAME, "Not enough free space on that drive.")
                return
        except Exception:
            pass
        row.set_status("Saving…", ACCENT)

        def work():
            try:
                shutil.move(src, dest)
                row.out_path = dest
                self.msgs.put(("row", (row, f"✓ Saved to {dest}", GOOD)))
                self._log(f"Moved {src} -> {dest}")
            except Exception as e:
                self.msgs.put(("row", (row, f"✕ Save failed: {e}", BAD)))
        threading.Thread(target=work, daemon=True).start()

    def _open_output(self):
        folder = self.output_dir.get().strip() or FOLDERS["output"]
        os.makedirs(folder, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(folder)

    def _cfix_auto(self):
        """🔍 Suggest for this video: measure the first movie and pick the colour-correction preset that suits it."""
        if not self.rows:
            messagebox.showinfo(APP_NAME, "Add a movie first.")
            return
        path = self.rows[0].path

        def work():
            from .colorfix import suggest
            try:
                p, why = suggest(path, log=self._log)
                self.ui.put(lambda: (self.cfix_var.set(p), self._log(f"🎨 Auto colour correction: {p} - {why}")))
            except Exception as e:      # noqa
                self._log(f"🎨 Could not measure the colours ({e})")
        threading.Thread(target=work, daemon=True).start()

    def _collect(self):
        js = self._collect_base()
        js.automatic_settings = bool(self.automatic_settings_var.get())
        if not js.automatic_settings:
            from .automatic_settings import manual
            manual(js)
        if getattr(self, "cfix_var", None) is not None:
            js.color_fix = self.cfix_var.get()
        return js

    def _collect_base(self):
        js = JobSettings(
            preset=getattr(self, "current_preset", "cinema"),
            model=self.model_var.get(),
            blend=[list(p) for p in self.custom_models.get(self.model_var.get()[len(CUSTOM_PREFIX):], [])]
            if self.model_var.get().startswith(CUSTOM_PREFIX) else [],
            output_format=next((k for k, v in FORMATS.items() if v[0] == self.format_var.get()), "full_sbs"),
            container=self.container_var.get().lower(),
            encoder=self.encoder_var.get(),
            target_size_gb=round(float(self.size_var.get()), 1),
            depth_resolution=0 if self.depthres_var.get() == "Auto" else int(self.depthres_var.get()),
            batch_size=0 if self.batch_var.get() == "Auto" else int(self.batch_var.get()),
            device=DEVICES.get(self.device_var.get(), "auto"),
            auto_adjust=bool(self.auto_var.get()),
            strength=round(float(self.strength_var.get()), 2),
            floating_window=bool(self.float_var.get()),
            swap_eyes=bool(self.swap_var.get()),
            subs_3d=bool(self.subs3d_var.get()) if hasattr(self, "subs3d_var") else True,
            vr_naming=bool(self.vr_var.get()) if hasattr(self, "vr_var") else False,
            occlusion_fill=bool(self.occ_var.get()) if hasattr(self, "occ_var") else True,
            studio3d=bool(self.studio_var.get()) if hasattr(self, "studio_var") else True,
            repair_3d=bool(self.repair3d_var.get()) if hasattr(self, "repair3d_var") else True,
            ai_paint=bool(self.aipaint_var.get()) if hasattr(self, "aipaint_var") else True,
            soft_edges=bool(self.softedge_var.get()) if hasattr(self, "softedge_var") else True,
            fast_depth=bool(self.fastdepth_var.get()) if hasattr(self, "fastdepth_var") else False,
            cine_pop=0.6 if (hasattr(self, "cinepop_var") and self.cinepop_var.get()) else 0.0,
            keep_temp=bool(self.keep_var.get()),
            speed=self.speed_var.get() if hasattr(self, "speed_var") else "Balanced",
            manual=bool(self.manual_var.get()),
            **{k: (int(round(v.get())) if k in self.INT_FIELDS else round(float(v.get()), 3))
               for k, v in self.manual_vars.items()},
            **{k: round(float(v.get()), 2) for k, v in getattr(self, "dfilter_vars", {}).items()},
        )
        if hasattr(self, "mm_on"):
            picks = self._mm_picks()
            js.adv_blend = picks
            js.blend_on = bool(self.mm_on.get())
            if js.blend_on and picks:       # the panel's 1-3 models replace the model menu
                js.model = CUSTOM_PREFIX + "Advanced panel blend"
                js.blend = picks
        return js

    def _out_path(self, src, s):
        from .engines import name_3d, step_name
        base = os.path.splitext(os.path.basename(src))[0]
        from .config import FORMATS
        fmt = FORMATS.get(s.output_format, FORMATS["full_sbs"])[1]
        folder = self.output_dir.get().strip() or os.path.dirname(src)
        vr = ""
        if s.output_format == "focus_2d":                 # 2D: no 3D tag / VR player tag
            return os.path.join(folder, f"{base} (Cinematic focus).{s.container}")
        from .config import MULTIVIEW
        if s.output_format in MULTIVIEW:                  # 🔮 the quilt tag the Looking Glass player reads
            return os.path.join(folder, f"{step_name(base, '3d')} (glasses-free)_{fmt}.{s.container}")
        if getattr(s, "vr_naming", False):
            from .config import VR_TAGS
            vr = VR_TAGS.get(s.output_format, "_LR")
        return os.path.join(folder, f"{name_3d(base, s.preset, fmt)}{vr}.{s.container}")

    def fine_tuning(self):
        t = getattr(self, "_ft_thread", None)
        return t is not None and t.is_alive()

    def _ft_tick(self):
        """🌙 Every minute: switched on, night, PC idle, nothing running, new pictures -> fine-tune."""
        try:
            self._resume_web_learning()                   # 🌐 paused for a job that has finished
        except Exception:
            pass
        try:                                              # 📁 the watch folder
            w = getattr(self, "_watcher", None)
            if w is not None and w.cfg.get("on"):
                w.tick()
        except Exception:
            pass
        # (the old colorizer's idle-time fine-tuning / community sharing / tutor were removed with it)
        try:
            self.after(FT_CHECK_MS, self._ft_tick)
        except Exception:
            pass

    def _check_virtual_memory(self, force=False):
        """🧠 Once at start (before any job): only when the page file is OFF or a FIXED size that is too small
        (or huge) - 🛠 Fix it for me / Open the setting / Not now. 'Not now' is not asked again for that setting."""
        try:
            from . import pagefile as PF
            cfg = PF.read_config()
            problem, text = PF.assess(cfg)
        except Exception:       # noqa
            return
        if not problem or (not force and PF.dismissed(cfg)) or self.busy_tool():
            return
        self._pf_dialog(PF, cfg, problem, text)

    def _pf_dialog(self, PF, cfg, problem, text):
        from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT
        w = ctk.CTkToplevel(self)
        w.title("🧠 Windows' virtual memory")
        w.configure(fg_color=BG)
        try:
            w.transient(self)
            w.attributes("-topmost", True)
        except Exception:
            pass
        c = ctk.CTkFrame(w, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="🧠 Windows' virtual memory", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=18, pady=(16, 4))
        fix_txt = ("🛠 Fix it for me: Windows asks once - press Yes. It switches on 'Automatically manage paging "
                   "file size' (Windows' own default: the page file grows and shrinks by itself, so nothing has to be "
                   "put back later). Then the PC needs one restart." if problem != "huge" else
                   "🛠 Fix it for me: Windows asks once - press Yes. It sets the virtual memory back to 'Automatically "
                   "manage' (Windows' own default) and gives the disk space back after a restart of the PC.")
        ctk.CTkLabel(c, text=text + "\n\n" + fix_txt + "\n\nNothing you are working on is lost: this is asked "
                     "now, before any job starts.", wraplength=620, justify="left", text_color=MUTED).pack(
            anchor="w", padx=18)
        msg = ctk.CTkLabel(c, text="", text_color=TEXT, wraplength=620, justify="left")
        msg.pack(anchor="w", padx=18, pady=(8, 0))
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=16)

        def done_fix():
            ok = PF.fix_automatic(log=self._log)

            def show():
                for b in row.winfo_children():
                    b.destroy()
                if not ok:
                    msg.configure(text="Nothing was changed (the Windows question was answered No). You can try "
                                       "again, or use 'Open the setting'.")
                    build()
                    return
                msg.configure(text="✓ Done. Windows uses it after a restart of the PC. Restart now? (Save your work "
                                   "in other programs first.) The program closes itself first.")
                ctk.CTkButton(row, text="🔄 Restart the PC now", fg_color=ACCENT, width=200, height=38,
                              command=lambda: (PF.restart_pc(log=self._log), w.destroy(), self._on_close())
                              ).pack(side="left")
                ctk.CTkButton(row, text="Later", fg_color=CARD_2, width=100, height=38,
                              command=w.destroy).pack(side="left", padx=8)
            self.ui.put(show)

        def fix():
            for b in row.winfo_children():
                b.configure(state="disabled")
            msg.configure(text="Windows is asking - press Yes in its window…")
            threading.Thread(target=done_fix, daemon=True, name="pagefile-fix").start()

        def manual():
            PF.open_settings()
            ini, mx = PF.custom_sizes(PF._ram_gb() or 16.0)
            msg.configure(text="In the window that opened: click the Advanced tab → under 'Virtual memory' click "
                               "Change… → tick 'Automatically manage paging file size for all drives' → OK → OK → "
                               "restart the PC.\n\nOr, if you prefer a fixed size: untick it → choose drive C: → "
                               f"Custom size → Initial size (MB): {ini:,} · Maximum size (MB): {mx:,} → Set → OK → "
                               "OK → restart the PC.")

        def later():
            PF.dismiss(cfg)
            self._log("🧠 Virtual memory left as it is (the program asks again only if the setting changes).")
            w.destroy()

        def build():
            ctk.CTkButton(row, text="🛠 Fix it for me (recommended)", fg_color=ACCENT, width=240, height=38,
                          command=fix).pack(side="left")
            ctk.CTkButton(row, text="Open the setting", fg_color=CARD_2, width=150, height=38,
                          command=manual).pack(side="left", padx=8)
            ctk.CTkButton(row, text="Not now", fg_color=CARD_2, width=100, height=38, command=later).pack(
                side="left")
        build()
        w.protocol("WM_DELETE_WINDOW", later)
        return w

    # ------------------------------------------------------------ ☰ Tools, ⌨ shortcuts, 📁 watch folder
    def _tools_menu(self, choice):
        try:
            self._tools_btn.set("☰ Tools")
        except Exception:
            pass
        from . import tools_windows as TW
        if choice.startswith("⚡"):
            from .pctune_gui import TuneWindow
            return TuneWindow(self)
        if choice.startswith("🔋"):
            return self.low_power_window()
        if choice.startswith("🖌"):
            return self.fix_area_window()
        if choice.startswith("📜"):
            from .license_terms import window
            return window(self)
        if choice.startswith("🔭"):
            from .scout_gui import ScoutWindow
            return ScoutWindow(self)
        if choice.startswith("🧠"):
            from .brain_gui import BrainWindow
            return BrainWindow(self)
        if choice.startswith("🎓"):
            from .tutor_gui import TutorWindow
            return TutorWindow(self)
        if choice.startswith("🌐"):
            from .github_publish import window
            return window(self)
        if choice.startswith("⬆"):
            from .updates_gui import UpdatesWindow
            return UpdatesWindow(self)
        if choice.startswith("🆚"):
            return self.open_ab()
        if choice.startswith("📁"):
            return TW.WatchWindow(self)
        if choice.startswith("📊"):
            from .stats import StatsWindow
            return StatsWindow(self)
        if choice.startswith("↶"):
            return TW.PreviousVersions(self)
        if choice.startswith("⌨"):
            return TW.shortcuts_window(self)
        if choice.startswith("✨"):
            from .whatsnew import WhatsNew
            return WhatsNew(self, APP_VERSION)
        return None

    def open_ab(self):
        """🆚 A/B compare on the tab you are on (its first video)."""
        key = self.current_page_key()
        if key == "3d":
            from .pipeline import Converter
            if not self.rows:
                messagebox.showinfo(APP_NAME, "Add a movie to the 3D tab first.")
                return None
            from .abcompare import ABCompare
            return ABCompare(self, "3d", self.rows[0].path, lambda s: Converter(s, log=self._log,
                             progress=lambda **k: None), self._collect)
        page = self.pages.get(key)
        tab = getattr(page, "KEY", None)
        if page is None or tab not in ("colorize", "restore", "upscale", "allinone", "audio") or not page.rows:
            messagebox.showinfo(APP_NAME, "Go to a tab with a video on it (Restore, Colorize, Upscale, All-in-One, "
                                          "Audio or 3D) first.")
            return None
        from .abcompare import ABCompare
        return ABCompare(self, tab, page.rows[0].path,
                         lambda s: page.engine(s, self._log, lambda **k: None, page.stop_event), page.collect)

    def _shortcuts(self):
        def page():
            k = self.current_page_key()
            return None if k == "3d" else self.pages.get(k)

        def add(e=None):
            p = page()
            (p._add_files if p is not None and hasattr(p, "_add_files") else self._add_files)()

        def start(e=None):
            p = page()
            (p.start_full if p is not None and hasattr(p, "start_full") else self._start_full)()

        def stop(e=None):
            p = page()
            if p is not None and hasattr(p, "_stop") and getattr(p, "worker", None) and p.worker.is_alive():
                p._stop()
            elif p is None and self.worker and self.worker.is_alive():
                self._stop()

        def recipes(e=None):
            p = page()
            (p.open_recipes if p is not None and hasattr(p, "open_recipes") else self.open_recipes)()
        order = ["3d", "restore", "upscale", "color", "allinone", "audio"]
        binds = [("<Control-o>", add), ("<F5>", start), ("<Escape>", stop), ("<Control-r>", recipes),
                 ("<Control-F>", lambda e: self.open_final_step()), ("<Control-S>", lambda e: self.open_start_screen())]
        binds += [(f"<Control-Key-{i + 1}>", lambda e, k=k: self.show_page(k)) for i, k in enumerate(order)]
        for seq, fn in binds:
            try:
                self.bind_all(seq, lambda e, fn=fn: (fn(e), "break")[1])
            except Exception:
                pass

    def watch_config(self, cfg=None):
        """📁 The watch folder (settings_extra['watch']) - looked at every minute (_ft_tick)."""
        from .watch import Watcher
        cfg = cfg if cfg is not None else (self.settings_extra.get("watch") or {})

        def done(outs, errs, took):
            def show():
                from .jobpage import TaskCompleteDialog
                TaskCompleteDialog(self, "📁 Watch folder - finished!", outs, errors=errs, elapsed=took)
            self.ui.put(show)
        if getattr(self, "_watcher", None) is None:
            self._watcher = Watcher(cfg, busy=self.busy_tool, log=self._log, done=done)
        else:
            self._watcher.cfg = cfg
        return self._watcher

    def open_recipes(self):
        """📋 The 3D tab's recipes."""
        from .recipes_gui import RecipesWindow

        def start(s):
            self._recipe_once = s
            self._start_full()
        return RecipesWindow(self, "3d", self._collect, start=start, title="🎬 3D",
                             video=lambda: self.rows[0].path if self.rows else None)

    def open_final_step(self, paths=None):
        """📦 Final step for movies you choose (or the given ones)."""
        if not paths:
            from tkinter import filedialog
            paths = filedialog.askopenfilenames(parent=self, title="📦 Final step - choose the movie(s)",
                                                filetypes=[("Videos", " ".join("*" + e for e in VIDEO_EXT)),
                                                           ("All files", "*.*")])
            paths = list(paths or [])
        if not paths:
            return None
        from .finish_gui import FinalStep
        return FinalStep(self, paths)

    def colour_editor(self, item, name=""):
        """🖌 (worker thread) the full-screen colour inspector & editor -> True (save) / False (keep colorized).
        Nobody answers within the review time: None (the repair is kept)."""
        from .repair3d import REVIEW_WAIT_S
        ev, res, win = threading.Event(), {"save": None}, {}

        def done(save):
            res["save"] = save
            ev.set()

        def show():
            from .colour_editor_gui import ColourEditor
            try:
                win["w"] = ColourEditor(self, item, done, log=self._log)
            except Exception as e:      # noqa
                self._log(f"🖌 The colour editor could not open ({type(e).__name__}).")
                res["error"] = e
                ev.set()
        self.ui.put(show)
        deadline = time.time() + REVIEW_WAIT_S
        while not ev.wait(1.0) and not self.stop_event.is_set():
            w = win.get("w")
            if time.time() > deadline and not (w is not None and (w._busy or w.S.changed())):
                break                                    # (never while you are editing or it is saving)
        if "error" in res:
            raise res["error"]
        if not ev.is_set():
            self._log("🖌 Nobody answered - the colour repair is kept.")

            def close():
                w = win.get("w")
                if w is not None:
                    try:
                        w._done = True
                        w.destroy()
                    except Exception:       # noqa
                        pass
            self.ui.put(close)
        return res["save"]

    def review_3d(self, items, name="", kind="3d"):
        """🔧 (worker thread) before / after of the repaired 3D shots -> which repairs to keep. Nobody answers
        within 15 minutes: None (the better repairs are kept by themselves)."""
        from .repair3d import REVIEW_WAIT_S
        ev, res, win = threading.Event(), {"keep": None}, {}

        def done(keep):
            res["keep"] = keep
            ev.set()

        def show():
            from .repair3d_gui import Review3D
            try:
                win["w"] = Review3D(self, items, done, name, kind=kind)
            except Exception:       # noqa
                ev.set()
        self.ui.put(show)
        deadline = time.time() + REVIEW_WAIT_S
        while not ev.wait(1.0) and time.time() < deadline and not self.stop_event.is_set():
            pass
        if not ev.is_set():
            if not self.stop_event.is_set():
                self._log("🔧 Nobody answered - the repairs that are clearly better are kept.")

            def close():
                w = win.get("w")
                if w is not None:
                    try:
                        w._done = True
                        w.destroy()
                    except Exception:
                        pass
            self.ui.put(close)
            return None
        return res["keep"]

    def pause_web_learning(self):
        """🌐 A video job starts: web learning stops where it is (nothing is lost) and carries on by itself once
        nothing is running any more - so it never slows a conversion down."""
        ai = self.pages.get("aiphotos")
        if ai is None or not getattr(ai, "_web_running", False):
            return False
        if not ai.stop.is_set():
            ai.stop.set()
            self._web_resume = True
            self._log("🌐 Learning from the web is paused while the video is processed - it carries on by itself "
                      "afterwards, from where it stopped.")
            try:
                ai.web_btn.configure(text="⏸ Paused for the video", state="disabled")
            except Exception:
                pass
        return True

    def _resume_web_learning(self):
        """🌐 Nothing running any more -> web learning carries on (only if it was paused for a job)."""
        if not getattr(self, "_web_resume", False) or self.busy_tool():
            return
        ai = self.pages.get("aiphotos")
        if ai is None:
            self._web_resume = False
            return
        if getattr(ai, "_web_running", False) or (ai.worker is not None and ai.worker.is_alive()):
            return                                         # still finishing the photo it was on
        self._web_resume = False
        self._log("🌐 Nothing is running any more - learning from the web carries on.")
        ai._web_toggle()

    def _done_window(self, title, note, err=None):
        """✓ / ✕ the job-complete window for a job that makes no video (+ 📄 report on an error)."""
        errors = []
        if err is not None:
            rep = None
            try:
                from .error_report import write
                rep = write(title, "", err, log_file=getattr(self, "log_file", None))
            except Exception:       # noqa
                pass
            from .errors import friendly
            errors = [dict(name=title, reason=friendly(err), report=rep)]
        try:
            from .jobpage import TaskCompleteDialog
            TaskCompleteDialog(self, title, [] if err else [title], errors=errors, videos=False, note=note)
        except Exception:       # noqa
            pass

    def stop_finetune(self):
        if self._ft_stop is not None:
            self._ft_stop.set()

    def start_finetune(self, manual=False):
        """Fine-tune DDColor Tiny in the background. Overnight: stops at 7 am or as soon as the PC is used."""
        from . import finetune as FT
        if self.fine_tuning():
            return
        stop = threading.Event()
        self._ft_stop = stop
        until = None if manual else FT.night_end()
        cp = self.pages.get("color")
        log = self._log

        def show(text=None):
            def f():
                try:
                    cp.ft_lbl.configure(text=text or FT.summary())
                    cp.ft_btn.configure(text="■ Stop fine-tuning" if self.fine_tuning() else "▶ Fine-tune now")
                except Exception:
                    pass
            self.ui.put(f)
        last = [0.0]

        def prog(stage="", fraction=0.0, **k):
            if fraction - last[0] >= 0.01 or fraction >= 1.0:
                last[0] = fraction
                show(f"🌙 Fine-tuning… {fraction:.0%}")

        def work():
            try:
                from .safety_guard import GUARD
                p = GUARD.wrap(prog, stop)               # 🛡 pauses when the PC gets too hot
            except Exception:       # noqa
                p = prog
            try:
                log("🌙 Fine-tuning DDColor Tiny on your approved films" +
                    (" (overnight - stops at 7 am or when you use the PC)." if not manual else "…"))
                r = FT.train(log=log, progress=p, stop=stop, until=until)
                if manual and r in ("better", "not better"):     # ✓ the job-complete window (+ 🔔 sound)
                    self.ui.put(lambda: self._done_window("Fine-tuning finished!", FT.settings()["last"].get(
                        "result", r)))
            except InterruptedError:
                log("🌙 Fine-tuning stopped - it carries on next time.")
            except Exception as e:      # noqa
                log(f"🌙 Fine-tuning stopped: {type(e).__name__}: {str(e)[:200]}")
                if manual:
                    self.ui.put(lambda e=e: self._done_window("Fine-tuning", "", e))
            finally:
                show()

        def watch():                                     # overnight: you are back -> pause at once
            while not stop.is_set() and self.fine_tuning():
                if not manual and FT.idle_minutes() < 1:
                    log("🌙 You are using the PC - fine-tuning paused (it carries on next time).")
                    stop.set()
                time.sleep(5)
        self._ft_thread = threading.Thread(target=work, daemon=True, name="finetune")
        self._ft_thread.start()
        threading.Thread(target=watch, daemon=True, name="finetune-watch").start()
        show("🌙 Fine-tuning…")

    def _auto_backup(self):
        """💾 Every 10 minutes while the program runs: back up what was learned, if anything changed (in the
        background - a backup takes well under a second). Nothing when automatic backup is switched off."""
        def w():
            try:
                from .learn_backup import backup
                backup(log=lambda m: None, reason="automatic (every 10 minutes)")
            except Exception:
                pass
        threading.Thread(target=w, daemon=True).start()
        try:
            self.after(BACKUP_EVERY_MS, self._auto_backup)
        except Exception:
            pass

    def _offer_restore(self):
        """💾 Every start (so also after a new install / reinstall of any version): the learning backups on this PC
        are searched and every learned file that is missing here is put back - by itself, nothing is asked."""
        def work():
            try:
                from .learn_backup import restore_missing
                n = restore_missing(log=self._log)
                if n:
                    self.ui.put(lambda: messagebox.showinfo(APP_NAME, (
                        f"💾 What Claude Colorizer AI and the 3D converter learned before was found on this PC and "
                        f"restored by itself ({n} file(s)) - nothing has to be learned again.")))
            except Exception as e:      # noqa
                self._log(f"💾 Learning backup check: {type(e).__name__}")
        threading.Thread(target=work, daemon=True, name="restore-learning").start()

    def _heartbeat(self):
        """🩺 every 30 s while a job runs: free RAM / virtual memory, graphics-card memory and temperature."""
        try:
            if self.busy_tool():
                from . import blackbox

                def w():
                    h = blackbox.health()
                    if h:
                        blackbox.write(time.strftime("%H:%M:%S  ") + h, self.log_file)
                threading.Thread(target=w, daemon=True).start()
        except Exception:
            pass
        try:
            self.after(30000, self._heartbeat)
        except Exception:
            pass

    def _show_last_run(self):
        """🛩 The last run closed by itself: say what was happening and the most likely reason."""
        r = self._last_run
        self._last_run = None
        if not r:
            return
        self._log("🛩 The program closed unexpectedly last time: " + r["why"])
        try:
            win = ctk.CTkToplevel(self)
            win.title(f"{APP_NAME} closed unexpectedly last time")
            win.geometry("860x560")
            win.configure(fg_color=BG)
            ctk.CTkLabel(win, text="🛩  The program closed by itself last time", text_color=TEXT,
                         font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=18, pady=(16, 4))
            ctk.CTkLabel(win, text="Most likely reason: " + r["why"], text_color="#f59e0b", wraplength=800,
                         justify="left").pack(anchor="w", padx=18, pady=(0, 8))
            box = ctk.CTkTextbox(win, height=330, fg_color=CARD, text_color=TEXT,
                                 font=ctk.CTkFont(family="Consolas", size=12))
            box.pack(fill="both", expand=True, padx=18)
            box.insert("end", "What it was doing last:\n" + "\n".join(r["lines"]) +
                       (("\n\nCrash details:\n" + r["fault"]) if r["fault"] else ""))
            box.configure(state="disabled")
            b = ctk.CTkFrame(win, fg_color="transparent")
            b.pack(fill="x", padx=18, pady=12)
            ctk.CTkButton(b, text="📂 Open the logs folder", fg_color=CARD,
                          command=lambda: os.startfile(FOLDERS["logs"]) if sys.platform == "win32"
                          else None).pack(side="left")
            ctk.CTkButton(b, text="OK", width=100, command=win.destroy).pack(side="right")
        except Exception:
            pass

    def _log(self, text):
        try:                                    # 🛩 straight to the session log - survives a sudden stop
            from . import blackbox
            blackbox.write(time.strftime("%H:%M:%S  ") + str(text).rstrip(), self.log_file)
        except Exception:
            pass
        self.msgs.put(("log", text))

    def _set_busy(self, busy):
        self.start_btn.configure(state="disabled" if busy else "normal",
                                 text="Converting…" if busy else "▶   Convert to 3D")
        self.stop_btn.configure(state="normal" if busy else "disabled")
        self.preview_btn.configure(state="disabled" if busy else "normal")
        self.test_btn.configure(state="disabled" if busy else "normal")

    # ------------------------------------------------------------ jobs
    def _start_full(self):
        self.test_mode = False
        self._confirm_save_folder()
        try:                                             # 🩺 Before you start - only shown when something is wrong
            from .preflight import ask, checks
            from .jobpage import row_done
            return ask(self, checks([r.path for r in self.rows if not row_done(r)]), self._start)
        except Exception:       # noqa
            self._start()

    def _quick_test(self):
        self.test_mode = True
        self._confirm_save_folder()
        self._start()

    def _start(self):
        pending0 = [r for r in self.rows if not row_done(r)]
        if pending0:
            try:
                from .diskspace import check
                from .ffmpeg_io import probe
                s0 = self._collect()
                msg = check(self.output_dir.get().strip(), max(probe(r.path).duration for r in pending0),
                            s0.target_size_gb * len(pending0))
                if msg and not messagebox.askyesno(APP_NAME, "Low hard-drive space:\n\n" + msg +
                                                   "\n\nStart anyway?"):
                    return
            except Exception:
                pass
        busy = self.busy_tool(pause_web=True)
        if busy:
            messagebox.showinfo(APP_NAME, f"{busy} is running. Please wait or stop it first "
                                          "(all tools use the graphics card).")
            return
        from .safety_guard import GUARD                # 🎮 other programs busy on the graphics card?
        from .gpu_free_gui import ask as gpu_window
        if pending0 and not GUARD.gpu_check(lambda t: messagebox.askyesno(APP_NAME, t),
                                            window=lambda u: gpu_window(self, u)):
            return
        from .safety_guard import before_job           # 🛩 idle AI photo model out, virtual memory checked
        if pending0 and not before_job(lambda t: messagebox.askyesno(APP_NAME, t), log=self._log):
            return
        pending = [r for r in self.rows if not row_done(r)]
        if not pending:
            messagebox.showinfo(APP_NAME, "Add at least one movie first.")
            return
        s = self._collect()
        rec = getattr(self, "_recipe_once", None)       # 📋 ▶ Start with a recipe: its settings, this once
        if rec is not None:
            self._recipe_once = None
            s = rec
            self._log("📋 Started with the recipe's settings.")
        from .speed_profile import apply
        s = apply(s, "3d", self.speed_optimized_var.get())
        self.free_up_for_job()                   # ⚡ power plan + stay awake
        self._save_settings()
        self.stop_event.clear()
        self._set_busy(True)
        self._t_start = time.time()
        self.worker = threading.Thread(target=self._run_jobs, args=(pending, s), daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_event.set()
        self.stage_lbl.configure(text="Stopping… (progress is saved)")

    def _run_jobs(self, rows, s):
        try:
            from .pipeline import Cancelled, Converter
        except Exception as e:
            self.msgs.put(("error", f"Could not load the conversion engine:\n{e}"))
            self.msgs.put(("done", None))
            return
        finals, failed = [], 0
        self._errors3d = []                               # ✕ (name, reason, error report) for the pop-up
        for n, row in enumerate(rows, 1):
            if self.stop_event.is_set():
                break
            self.msgs.put(("movie", (n, len(rows), os.path.basename(row.path), self.tool_ops("3d"))))
            self.msgs.put(("row", (row, "Working…", ACCENT)))
            self.msgs.put(("job", f"{n} / {len(rows)}"))
            out = self._out_path(row.path, s)
            clip = None
            try:
                src = row.path
                trim = getattr(row, "trim", None)
                if trim and not self.test_mode:       # ✂ only part of the video
                    from .quicktest import make_trim, trim_out
                    out = trim_out(out)
                    clip = src = make_trim(row.path, trim[0], trim[1], log=self._log)
                if self.test_mode:                    # 🧪 quick test: 30 s from the middle
                    from .quicktest import clear_stale, make_clip, test_out
                    out = test_out(out)
                    clear_stale(out)
                    clip = src = make_clip(row.path, log=self._log)
                s_row = self._row_settings_3d(s, row)
                from .safety_guard import GUARD
                if self.test_mode and hasattr(s_row, "repair_3d"):
                    s_row.repair_3d = False                 # (🧪 a test clip: no repair pass)
                conv = Converter(s_row, log=self._log,
                                 progress=GUARD.wrap(lambda **k: self.msgs.put(("progress", k)), self.stop_event),
                                 stop_event=self.stop_event)
                conv.review_3d = lambda items, n=os.path.basename(out): self.review_3d(items, n)
                t_row = time.time()
                conv.convert(src, out)
                try:                                     # 📊
                    from . import stats
                    stats.record("3d", src, time.time() - t_row, True, s_row, out)
                except Exception as exc:       # noqa
                    self._log("Could not save processing statistics: {}".format(exc))
                if not self.test_mode and os.path.exists(out):   # 🎬 parts with their own recipe
                    try:
                        from . import scene_recipes
                        scene_recipes.apply("3d", src, out, s_row, lambda s2: Converter(
                            s2, log=self._log, progress=lambda **k: None, stop_event=self.stop_event),
                            log=self._log, stop=self.stop_event, video=row.path)
                    except Cancelled:
                        raise
                    except Exception as e:      # noqa
                        self._log(f"🎬 Per-scene settings skipped ({type(e).__name__}: {e})")
                if not self.test_mode and os.path.isfile(out) and not self.stop_event.is_set():
                    from . import tab_learning_sync
                    tab_learning_sync.observe_job("3d", src, s_row, time.time() - t_row,
                                                  output=out, app=self, log=self._log)
                done_txt = "🧪 Test done" if self.test_mode else "✓ Done"
                self.msgs.put(("row", (row, f"{done_txt} → {out}", GOOD)))
                self.msgs.put(("finished", (row, out)))
                finals.append(out)
            except Cancelled:
                self.msgs.put(("row", (row, "Paused – press Convert to resume", MUTED)))
                break
            except Exception as e:
                self._log(traceback.format_exc())
                from .errors import friendly
                self._log("➜ " + friendly(e))
                self.msgs.put(("row", (row, "✕ " + friendly(e), BAD)))
                failed += 1
                rep = None
                try:                                     # 📄 everything needed to repair it later
                    from .error_report import write
                    rep = write("3D conversion", row.path, e, settings=s, log_file=self.log_file)
                    self._log(f"📄 Error report saved: {rep}")
                except Exception:       # noqa
                    pass
                self._errors3d.append(dict(name=os.path.basename(row.path), reason=friendly(e), report=rep,
                                           video=row.path))
            finally:
                if clip:
                    from .quicktest import cleanup
                    cleanup(clip)
        self.msgs.put(("done", (finals, failed)))

    def _job_timer(self):
        """⏱ the 3D tab's time-left / FPS estimator and its progress window."""
        if getattr(self, "_timer", None) is None:
            from .job_timer import JobTimer
            self._timer = JobTimer(self, "3D conversion")
        return self._timer

    def _poll(self):
        try:
            while True:
                kind, data = self.msgs.get_nowait()
                if kind == "log":
                    self.log_box.configure(state="normal")
                    line = time.strftime("%H:%M:%S  ") + str(data).rstrip() + "\n"
                    self.log_box.insert("end", line)          # (the file got it already: _log)
                    self.log_box.see("end")
                    self.log_box.configure(state="disabled")
                elif kind == "movie":
                    self.ops.start_movie(*data)
                    self._fps_stage = None
                    self.stat_labels["speed"].configure(text="–")
                    self.stat_labels["frames"].configure(text="–")
                    self.stat_labels["eta"].configure(text="–")
                    self._job_timer().start_movie(self.ops.movie, getattr(self, "_t_start", None))
                elif kind == "progress" and "preview" in data:
                    before, sbs = data["preview"]
                    self.preview_images = self._images_3d(before, sbs)
                    f = data.get("preview_frame")
                    self._badge("● LIVE", "#ef4444", f"converting frame {f:,}" if f is not None else "converting")
                    self._show_preview()
                elif kind == "progress":
                    if data.get("stage", "") != getattr(self, "_fps_stage", None):
                        self._fps_stage = data.get("stage", "")
                        self.stat_labels["speed"].configure(text="–")
                        self.stat_labels["frames"].configure(text="–")
                        self.stat_labels["eta"].configure(text="–")
                    timer = self._job_timer()
                    est = timer.progress(data)      # ⏱ estimated for steps without fps / eta
                    self.ops.update(data.get("stage", ""), data.get("fraction", 0), est["eta"])
                    frac = max(0.0, min(1.0, data.get("fraction", 0)))
                    self.bar.set(frac)
                    self.stage_lbl.configure(text=data.get("stage", ""))
                    self.pct_lbl.configure(text=f"{frac:.1%}")
                    from .job_timer import apply_labels
                    apply_labels(self.stat_labels, est)
                    if timer.win is not None and timer.win.alive():
                        timer.win.update(est, self.ops.total_time.cget("text"))
                elif kind == "result":
                    self.preview_images = data
                    self._badge("✓ RESULT", GOOD, "finished 3D file - move “Moment” and press ✓ Result to compare")
                    self._show_preview()
                elif kind == "row":
                    row, text, color = data
                    if row.winfo_exists():
                        row.set_status(text, color)
                elif kind == "finished":
                    row, out = data
                    self._last_pair = (row.path, out)
                    if row.winfo_exists():
                        row.set_finished(out, self._save_row_to)
                elif kind == "job":
                    self.stat_labels["job"].configure(text=data)
                elif kind == "preview":
                    self.preview_images = data
                    self.preview_btn.configure(state="normal", text="👁  Preview")
                    quiet = getattr(self, "_pv_quiet", False)
                    self._badge("● LIVE PREVIEW" if quiet else "PREVIEW", "#3b82f6",
                                "updated automatically after a setting changed" if quiet
                                else "single frame with the current settings")
                    self._show_preview()
                    if quiet:                         # live updates also show in their own window
                        from .livepreview import open_window
                        open_window(self, self, "3D conversion", auto=True)
                elif kind == "error":
                    self.preview_btn.configure(state="normal", text="👁  Preview")
                    messagebox.showerror(APP_NAME, data)
                elif kind == "pv_quiet":          # live preview failed: just note it, no popup
                    self.preview_btn.configure(state="normal", text="👁  Preview")
                    self._log("Live preview: " + data.splitlines()[-1])
                elif kind == "done":
                    self._job_timer().finish()
                    self._set_busy(False)
                    self.after(300, self.restore_freeup)     # ⚡ your own power plan back
                    self.ops.complete(self.stop_event.is_set())
                    if not self.stop_event.is_set():
                        self.stage_lbl.configure(text="All done 🎉")
                        self._show_result()
                        finals, failed = data if data else ([], 0)
                        if finals or failed:                   # ✓ task-complete pop-up
                            from .jobpage import TaskCompleteDialog
                            TaskCompleteDialog(self, "3D conversion finished!", finals, failed=failed,
                                               elapsed=time.time() - getattr(self, "_t_start", time.time()),
                                               test=self.test_mode, errors=list(getattr(self, "_errors3d", [])),
                                               retry=self._start_full if failed else None)
                        self.after(1500, self.job_finished)           # ⏻ sleep / shut down if chosen
                    else:
                        self.stage_lbl.configure(text="Paused")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ------------------------------------------------------------ preview
    def _row_settings_3d(self, s, row):
        """Settings for one movie: 🔍 its analysed best settings, unless you changed that setting yourself."""
        s_row = JobSettings.from_dict(s.to_dict())
        s_row.scene_depth = list(getattr(row, "scene_depth", []))
        from .smart import merge
        if not hasattr(s_row, "automatic_settings"):
            s_row = merge(s_row, getattr(row, "smart_o", None), getattr(self, "_smart_snap", None))
        gb = self._recommended_3d(row, s_row.output_format)[0]
        if getattr(self, "auto_size_var", None) is not None and self.auto_size_var.get() and gb is not None:
            s_row.target_size_gb = gb                  # 🤖 Auto size: this movie's own recommended size
        else:
            s_row.target_size_gb = round(float(self.size_var.get()), 1)
        return s_row

    def _recommended_3d(self, row, fmt=None):
        a = getattr(row, "smart_a", None)
        if not a:
            return None, ""
        from .smart import recommend_size
        if fmt is None:
            fmt = next((k for k, v in FORMATS.items() if v[0] == self.format_var.get()), "full_sbs") \
                if hasattr(self, "format_var") else "full_sbs"
        return recommend_size(a, a.get("height"), layout=fmt)

    def show_recommended_size_3d(self):
        ui = getattr(self, "size_ui", None)
        if ui is None:
            return
        for r in self.rows:
            gb, why = self._recommended_3d(r)
            if gb is not None:
                ui.set_recommended(gb, why, os.path.basename(r.path))
                return
        ui.set_recommended(None)

    def _live_toggle(self):
        self.settings_extra["live_preview"] = bool(self.live_var.get())
        self._save_settings()

    def _preview(self, quiet=False):
        if not self.rows:
            if not quiet:
                messagebox.showinfo(APP_NAME, "Add a movie first.")
            return
        path = self.rows[0].path
        s = self._collect()
        s = self._row_settings_3d(s, self.rows[0])
        from .speed_profile import apply
        s = apply(s, "3d", self.speed_optimized_var.get())
        frac = float(self.time_var.get())
        if not quiet:
            self.live.mark_current()
        self._pv_quiet = quiet
        self.preview_btn.configure(state="disabled", text="Live…" if quiet else "Rendering…")

        def work():
            try:
                from .ffmpeg_io import probe, read_frame_at
                from .pipeline import Converter
                info = probe(path)
                t = info.duration * frac
                conv = Converter(s, log=self._log)
                sbs, ana = conv.preview(path, t)
                orig = read_frame_at(info, t)
                self.msgs.put(("preview", {"3D frame": sbs, "Anaglyph": ana, "Original": orig}))
            except Exception as e:
                self._log(traceback.format_exc())
                self.msgs.put(("pv_quiet" if quiet else "error", f"Preview failed:\n{e}"))

        threading.Thread(target=work, daemon=True).start()

    def _open_compare(self):
        w = getattr(self, "_compare", None)
        if w is not None and w.winfo_exists():
            w.lift()
            return
        from .livepreview import open_window
        open_window(self, self, "3D conversion")

    def app_extra(self):
        return self.settings_extra

    def _badge(self, text, color, caption=""):
        self.pv_badge.configure(text=f"  {text}  ", fg_color=color, text_color="white")
        self.pv_caption.configure(text=caption)

    def _images_3d(self, before, sbs, fmt=None):
        import numpy as np
        from .config import FORMATS
        fmt = fmt or (self.format_var.get() if hasattr(self, "format_var") else FORMATS["full_sbs"][0])
        if fmt == FORMATS["focus_2d"][0] or fmt in (FORMATS["lkg_portrait"][0], FORMATS["lkg_landscape"][0]):
            return {"Original": before, "3D frame": sbs, "Anaglyph": sbs}   # 2D focus / quilt: no anaglyph
        ou = any(v[0] == fmt and v[2] for v in FORMATS.values())
        if ou:   # over-under: left eye on top
            half = sbs.shape[0] // 2
            l, r = sbs[:half], sbs[half:2 * half]
        else:
            half = sbs.shape[1] // 2
            l, r = sbs[:, :half], sbs[:, half:2 * half]
        ana = np.stack([l[..., 0], r[..., 1], r[..., 2]], axis=-1)
        return {"Original": before, "3D frame": sbs, "Anaglyph": ana}

    def _show_result(self):
        """AFTER: frame of the finished 3D file at the 'Moment' position."""
        if not self._last_pair:
            return
        src, out = self._last_pair
        frac = float(self.time_var.get())
        fmt = self.format_var.get()

        def work():
            try:
                from .ffmpeg_io import probe, read_frame_at
                from .live import shrink
                si, oi = probe(src), probe(out)
                b, a = read_frame_at(si, si.duration * frac), read_frame_at(oi, oi.duration * frac)
                if b is not None and a is not None:
                    self.msgs.put(("result", self._images_3d(shrink(b), shrink(a, 1440), fmt)))
            except Exception as e:
                self._log(f"Result preview failed: {e}")
        threading.Thread(target=work, daemon=True).start()

    def _show_preview(self):
        if not self.preview_images:
            return
        img = self.preview_images.get(self.preview_mode.get())
        if img is None:
            return
        pil = Image.fromarray(img)
        bw = max(100, self.preview_label.winfo_width() - 16)
        bh = max(100, self.preview_label.winfo_height() - 16)
        scale = min(bw / pil.width, bh / pil.height)
        size = (max(1, int(pil.width * scale)), max(1, int(pil.height * scale)))
        cimg = ctk.CTkImage(light_image=pil, dark_image=pil, size=size)
        self.preview_label.configure(image=cimg, text="")
        self.preview_label._img_ref = cimg

    # ------------------------------------------------------------ misc
    def _detect_gpu(self):
        choice = DEVICES.get(self.device_var.get(), "auto") if hasattr(self, "device_var") else "auto"
        self.gpu_badge.configure(text="  Detecting GPU…  ", text_color=MUTED)

        def work():
            try:
                from . import hardware
                p = hardware.detect(choice)
                color = {"nvidia": "#76b900", "amd": "#ed1c24", "intel": "#0071c5"}.get(p.vendor, "#f59e0b")
                extra = "" if p.vendor != "cpu" else " (slow)"
                text = f"  ● {p.describe()}{extra}  ·  auto batch {p.batch_size}  "
                self.hw_profile = p
                rec, why = model_recommendation(p)
                self.ui.put(lambda: self.gpu_badge.configure(text=text, text_color=color))
                self.ui.put(lambda: self.rec_lbl.configure(
                    text=f"★ Recommended for your GPU: {rec}  (Auto uses this - click to select it)"))
                self._log(f"Detected: {p.describe()} -> batch {p.batch_size}, {p.model}, "
                          f"depth {p.depth_resolution}px, encoders {', '.join(p.encoders) or 'software'}")
                snap = self.machine_profile
                self._log(f"First-run profile: CPU {snap['cpu']}, RAM {snap['ram_gb']} GB, GPU {snap['gpu']}, "
                          f"VRAM {snap['vram_gb'] if snap['vram_gb'] is not None else 'unknown'} GB, "
                          f"commit limit {snap['commit_limit_gb']} GB, install-drive free {snap['disk_free_gb']} GB.")
                try:                                     # 🖥 the whole PC -> safe limits for every tool
                    from .sysprofile import get as pc_profile
                    pc = pc_profile()
                    self._log(f"🖥 This PC: {pc.describe()}")
                    self._log(f"   → {pc.settings_line()}")
                    for n in pc.notes:
                        self._log("   • " + n)
                except Exception as e:      # noqa
                    self._log(f"PC scan: {type(e).__name__}")
            except Exception as e:
                self.ui.put(lambda: self.gpu_badge.configure(
                    text="  ● PyTorch missing – run the installer  ", text_color=BAD))
                self._log(f"GPU detection failed: {e}")
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ guide
    def _open_guide(self):
        if getattr(self, "_guide", None) is not None and self._guide.winfo_exists():
            self._guide.lift()
            return

        def closed(show_again):
            self.settings_extra["show_guide"] = show_again
            self._save_settings()
        self._guide = TutorialWindow(self, self.hw_profile, on_close=closed,
                                     show_again=self.settings_extra.get("show_guide", True))

    def _update_temp(self):
        def work():
            try:
                from .diskspace import temp_size_gb
                gb = temp_size_gb()
                self.ui.put(lambda: self.temp_lbl.configure(
                    text=f"{gb:.1f} GB used by unfinished/stopped jobs" if gb > 0.05 else "no temporary files"))
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _clear_temp(self):
        if self.busy_tool():
            messagebox.showinfo(APP_NAME, "Please wait until the running job has finished.")
            return
        if not messagebox.askyesno(APP_NAME, "Delete all temporary files?\n\nStopped jobs will then start "
                                             "from the beginning instead of resuming. Finished movies are not "
                                             "touched."):
            return
        from .diskspace import clear_temp
        gb = clear_temp()
        self.temp_lbl.configure(text=f"freed {gb:.1f} GB")

    # ------------------------------------------------------------ 🏆 Optimal 3D Auto 1 Click
    def _optimal_3d(self):
        """Analyse every movie, 3 best depth models blended + maximum-quality settings, then convert."""
        busy = self.busy_tool(pause_web=True)
        if busy:
            messagebox.showinfo(APP_NAME, f"{busy} is running. Please wait or stop it first.")
            return
        if not self.rows:
            messagebox.showinfo(APP_NAME, "Add a movie first.")
            return
        rows = [r for r in self.rows if not row_done(r)] or list(self.rows)
        if not messagebox.askyesno(APP_NAME, (
                f"🏆 Optimal 3D Auto 1 Click - {len(rows)} movie{'s' if len(rows) != 1 else ''}\n\n"
                "⚠ This is a long and demanding process: every frame gets 3 depth AI models blended together "
                "at the highest detail - roughly 3x (or more) the time of a normal conversion. A full-length film "
                "can take many hours; it's best left running overnight.\n\n"
                "The movies are analysed first, then the conversion starts by itself.\n\nStart now?")):
            return
        self.optimal_btn.configure(state="disabled", text="🏆  Analysing the movie(s)…")
        for r in rows:
            r.set_status("🏆 Analysing the movie for the optimal 3D settings…", ACCENT)

        def work():
            from .smart import analyse
            res = []
            for r in rows:
                try:
                    res.append((r, analyse(r.path, log=self._log)))
                except Exception as e:      # noqa
                    self._log(f"Optimal 3D: analysis failed for {os.path.basename(r.path)}: {e}")
            self.ui.put(lambda: self._optimal_go(res, rows))
        threading.Thread(target=work, daemon=True).start()

    def _optimal_go(self, res, rows):
        from .smart import for_tab
        from .smart_gui import vram
        self.optimal_btn.configure(state="normal", text="🏆  Optimal 3D Auto 1 Click")
        v = vram(self)
        for row, a in res:                               # 1. AI-optimal settings for each movie
            row.smart_o, _ = for_tab("3d", a, v)
            row.smart_a = a
            row.set_status("🏆 " + a["summary"], ACCENT)
        if res:
            self.apply_smart_3d(*for_tab("3d", res[0][1], v))
        self._smart_snap = self._collect().to_dict()     # what follows counts as your choice (kept per movie)
        self._titan_3d()                                 # 2.+3. 3 best depth models blended, maximum quality
        if hasattr(self, "auto_size_var"):          # 💾 every movie at its own recommended size (up to 15 GB)
            self.auto_size_var.set(True)
            self.settings_extra["auto_size_3d"] = True
        self.show_recommended_size_3d()
        picks = ", ".join(f"{n} {w:.0f}%" for n, w in self._mm_picks()) if hasattr(self, "_mm_picks") else ""
        self._log(f"🏆 Optimal 3D: {len(res)} of {len(rows)} movie(s) analysed; depth blend: {picks}; "
                  f"depth detail {self.depthres_var.get()}, Quality speed, recommended file size per movie. "
                  "Starting the conversion…")
        self._start_full()                               # 5. convert (🎬 Studio 3D on via _titan_3d)

    # ------------------------------------------------------------ 🔍 smart analyse (3D tab)
    def _smart3d(self, rows=None, auto=False):
        rows = [r for r in (rows or self.rows) if r in self.rows]
        if not rows:
            if not self.rows:
                messagebox.showinfo(APP_NAME, "Add a movie first.")
            return
        self.smart_btn.configure(state="disabled", text="Analysing…")
        for r in rows:
            r.set_status("🔍 Analysing the movie…", ACCENT)

        def work():
            from .smart import analyse
            res = []
            for r in rows:
                try:
                    res.append((r, analyse(r.path, log=self._log)))
                except Exception as e:      # noqa
                    self._log(f"Smart analyse failed: {e}")
            self.ui.put(lambda: self._smart3d_done(res, auto))
        threading.Thread(target=work, daemon=True).start()

    def _smart3d_done(self, res, auto=False):
        from .smart import for_tab
        from .smart_gui import SmartReport, vram
        self.smart_btn.configure(state="normal", text="🔍 Smart analyse")
        if not res:
            return
        for row, a in res:
            row.smart_o, _ = for_tab("3d", a, vram(self))
            row.smart_a = a
            row.set_status("🔍 " + a["summary"], ACCENT)
        self.show_recommended_size_3d()
        if auto:                       # quiet: per-movie settings only, your controls stay as they are
            if getattr(self, "_smart_snap", None) is None:
                self._smart_snap = self._collect().to_dict()
            return
        self.apply_smart_3d(*for_tab("3d", res[0][1], vram(self)))
        self._smart_snap = self._collect().to_dict()     # to notice later manual changes
        applied = None
        if self.settings_extra.get("smart_all", True):     # optimise every tab for this video
            from .smart_gui import apply_all
            applied = apply_all(self, res[0][1])
            self._log(f"🔍 Best settings for this movie set on all {len(applied)} tabs.")
        SmartReport(self, res[0][1], "3d", others=len(res) - 1, applied=applied)

    def apply_smart_3d(self, o, why):
        """Show the recommended 3D settings in the controls (first movie)."""
        self.depthres_var.set(str(o.get("depth_resolution", "Auto")))
        if o.get("color_fix") and getattr(self, "cfix_var", None) is not None:
            self.cfix_var.set(o["color_fix"])
        if o.get("preset") in getattr(self, "preset_cards", {}):
            self._select_preset(o["preset"])
        for k, var in (("strength", "strength_var"), ("auto_adjust", "auto_var"), ("floating_window", "float_var"),
                       ("occlusion_fill", "occ_var"), ("subs_3d", "subs3d_var"), ("studio3d", "studio_var"),
                       ("repair_3d", "repair3d_var")):
            if k in o and hasattr(self, var):
                getattr(self, var).set(o[k])
        if "strength" in o and hasattr(self, "strength_lbl"):
            self.strength_lbl.configure(text=f"{o['strength']:.0%}")
        if "target_size_gb" in o:
            self.size_var.set(min(max(float(o["target_size_gb"]), MIN_SIZE_GB), MAX_SIZE_GB))
            try:
                self.size_lbl.configure(text=f"{self.size_var.get():.1f} GB")
            except Exception:
                pass
        for k in ("d_guided", "d_detail", "d_temporal"):
            if k in o and k in getattr(self, "dfilter_vars", {}):
                self.dfilter_vars[k].set(o[k])
        if o.get("blend") and hasattr(self, "mm_rows"):
            for i, (mv, wv, _, _, wl) in enumerate(self.mm_rows):
                n, w = o["blend"][i] if i < len(o["blend"]) else (self.MM_NONE, 25)
                mv.set(n)
                wv.set(w)
                wl.configure(text=f"{w:.0f}%")
            self.mm_on.set(True)
            self._mm_state()

    def _open_scenes(self, row):
        from .scene_editor import SceneDepthEditor
        SceneDepthEditor(self, row, on_saved=lambda r: r.scenes_changed())

    # ------------------------------------------------------------ 💾 projects
    def _project_menu(self):
        import tkinter as tk
        m = tk.Menu(self, tearoff=0)
        m.add_command(label="💾  Save project…", command=self._save_project)
        m.add_command(label="📂  Open project…", command=self._open_project)
        last = self.settings_extra.get("last_project")
        if last and os.path.exists(last):
            m.add_separator()
            m.add_command(label="↻  Reopen " + os.path.basename(last), command=lambda: self._open_project(last))
        try:
            m.tk_popup(self.proj_btn.winfo_rootx(), self.proj_btn.winfo_rooty() + self.proj_btn.winfo_height())
        finally:
            m.grab_release()

    def _save_project(self):
        from .project import EXT, save
        last = self.settings_extra.get("last_project") or ""
        p = filedialog.asksaveasfilename(title="Save project", defaultextension=EXT,
                                         initialdir=os.path.dirname(last) or None,
                                         initialfile=os.path.basename(last) or "My film project" + EXT,
                                         filetypes=[("All In One Cinema 3D Deluxe project", "*" + EXT)])
        if not p:
            return
        try:
            p = save(self, p)
            self._log(f"💾 Project saved: {p}")
            messagebox.showinfo(APP_NAME, f"Project saved:\n{p}\n\nIt remembers every tab's videos, their "
                                          "own settings and scene edits, and all tab settings (not the videos "
                                          "themselves).")
        except Exception as e:      # noqa
            messagebox.showerror(APP_NAME, f"Could not save the project:\n{e}")

    def _open_project(self, path=None):
        from .project import EXT, missing_videos, prepare_open, restart
        if self.busy_tool() or (self.worker and self.worker.is_alive()):
            messagebox.showinfo(APP_NAME, "Please wait until the running job has finished (or stop it) "
                                          "before opening a project.")
            return
        if path is None:
            path = filedialog.askopenfilename(title="Open project",
                                              filetypes=[("All In One Cinema 3D Deluxe project", "*" + EXT)])
            if not path:
                return
        try:
            from .project import load
            miss = missing_videos(load(path))
            note = (f"\n\n{len(miss)} video(s) of this project were not found and are left out.") if miss else ""
            if not messagebox.askyesno(APP_NAME, f"Open the project {os.path.basename(path)}?\n\nThe program "
                                                 "restarts with the project's videos and settings (your current "
                                                 f"set-up is replaced - save it first if you want to keep it).{note}"):
                return
            self._save_settings()
            prepare_open(self, path)
            restart()
            self.destroy()
        except Exception as e:      # noqa
            messagebox.showerror(APP_NAME, f"Could not open the project:\n{e}")

    def _open_pending_project(self):
        from .project import apply_pending
        try:
            apply_pending(self)
        except Exception as e:      # noqa
            self._log(f"💾 Project could not be loaded completely: {e}")

    def _make_report(self):
        """🧾 One file with logs, self-test, system info and settings (no keys, no videos) on the Desktop."""
        def work():
            try:
                from .report import make
                path = make(self)
                self.ui.put(lambda: self._report_done(path))
            except Exception as e:      # noqa
                msg = str(e)
                self.ui.put(lambda: messagebox.showerror(APP_NAME, f"Could not make the report:\n{msg}"))
        self._log("🧾 Making a problem report…")
        threading.Thread(target=work, daemon=True).start()

    def _report_done(self, path):
        self._log(f"🧾 Report saved: {path}")
        if messagebox.askyesno(APP_NAME, f"Problem report saved:\n\n{path}\n\nIt contains logs, the self-test, "
                                         "system information and settings - no API keys, tokens or videos.\n"
                                         "Send this file to get help.\n\nShow it in its folder?"):
            try:
                subprocess.Popen(["explorer", "/select,", path])
            except Exception:
                pass

    def _hover_help(self):
        """Give every control (also in tabs/windows opened later) a hover box with a detailed explanation."""
        try:
            from .tooltips import attach_all
            attach_all(self)
        except Exception:
            pass
        self.after(2500, self._hover_help)

    def _set_codec(self, v):
        from . import ffmpeg_io as fio
        fio.CODEC = "av1" if v.startswith("AV1") else "hevc"
        fio.FILM_GRAIN = 8 if v == "AV1 + grain" else 0
        self.settings_extra["codec"] = "av1grain" if fio.FILM_GRAIN else fio.CODEC
        self._save_settings()

    def _open_queue(self):
        if getattr(self, "_queue_win", None) is not None and self._queue_win.winfo_exists():
            self._queue_win.lift()
            return
        from .queue_gui import QueueWindow
        self._queue_win = QueueWindow(self)

    def _open_selftest(self):
        if getattr(self, "_selftest_win", None) is not None and self._selftest_win.winfo_exists():
            self._selftest_win.lift()
            return
        from .selftest_gui import SelfTestWindow
        self._selftest_win = SelfTestWindow(self)

    def _open_about(self):
        if getattr(self, "_about", None) is not None and self._about.winfo_exists():
            self._about.lift()
            return
        from .about import AboutWindow
        self._about = AboutWindow(self)

    def _model_values(self):
        return [AUTO] + list(MODEL_INFO.keys()) + [CUSTOM_PREFIX + n for n in self.custom_models]

    def _open_models(self):
        if getattr(self, "_models_win", None) is not None and self._models_win.winfo_exists():
            self._models_win.lift()
            return
        from .model_manager import ModelManager

        def saved(name, parts):
            self.custom_models[name] = parts
            self.model_menu.configure(values=self._model_values())
            self.model_var.set(CUSTOM_PREFIX + name)
            self._save_settings()

        def deleted(name):
            self.custom_models.pop(name, None)
            self.model_menu.configure(values=self._model_values())
            if self.model_var.get() == CUSTOM_PREFIX + name:
                self.model_var.set(AUTO)
            self._save_settings()
        rec = self.hw_profile.model if self.hw_profile else None
        self._models_win = ModelManager(self, self.custom_models, recommended=rec,
                                        on_save=saved, on_delete=deleted)

    def _apply_recommended(self):
        if not self.hw_profile:
            return
        self.model_var.set(self.hw_profile.model)

    # ------------------------------------------------------------ TensorRT (advanced, NVIDIA)
    def _build_trt(self, a, row):
        from . import trt
        trt.ENABLED = False          # TensorRT removed: plain CUDA at its fastest settings everywhere
        pb = ctk.CTkFrame(a, fg_color=CARD_2, corner_radius=10)
        pb.grid(row=row + 1, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 14))
        self.power_var = ctk.BooleanVar(value=bool(self.settings_extra.get("power_boost", True)))
        ctk.CTkSwitch(pb, text="⚡ High-performance power plan + no sleep while processing (all tools)",
                      variable=self.power_var, progress_color=ACCENT, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._set_power).pack(side="left", padx=12, pady=10)
        info_icon(pb, "While a job runs, Windows uses its 'Ultimate Performance' or 'High performance' power "
                      "plan (the processor is not slowed down to save power) and the PC does not go to sleep. "
                      "Your own power plan comes back when the job ends, when the program closes, or after a "
                      "crash at the next start. Nothing is installed or changed permanently.").pack(side="left")
        wb = ctk.CTkFrame(a, fg_color=CARD_2, corner_radius=10)
        wb.grid(row=row + 2, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 14))
        ctk.CTkLabel(wb, text="📂 Work folder", text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold")).pack(
            side="left", padx=12, pady=10)
        info_icon(wb, "Where the large temporary files go: 3D blocks, All-in-One in-between files and the parts "
                      "that let stopped jobs resume. Put it on your FASTEST drive (an SSD / NVMe, not a hard disk) "
                      "with plenty of free space - jobs read and write tens of GB here. Change it only when no job "
                      "is paused: a paused job resumes from the folder it started in.").pack(side="left")
        ctk.CTkButton(wb, text="Choose…", width=80, height=28, fg_color=CARD, command=self._pick_work_dir).pack(
            side="right", padx=(4, 12))
        ctk.CTkButton(wb, text="Default", width=70, height=28, fg_color=CARD, command=self._reset_work_dir).pack(
            side="right")
        cur = self.settings_extra.get("work_dir")
        self.work_lbl = ctk.CTkLabel(wb, text=(cur if cur else FOLDERS["temp"] + "  (default)"), text_color=MUTED,
                                     font=ctk.CTkFont(size=11))
        self.work_lbl.pack(side="left", padx=8)

    # ------------------------------------------------------------ 📂 work folder (temporary files)
    DEFAULT_WORK = FOLDERS["temp"]

    def _apply_work_dir(self, path):
        """Temporary files (3D blocks, All-in-One in-between files, resumable parts) go here."""
        if path:
            try:
                os.makedirs(path, exist_ok=True)
                FOLDERS["temp"] = path
                return True
            except OSError:
                pass
        FOLDERS["temp"] = self.DEFAULT_WORK
        return False

    def _pick_work_dir(self):
        from tkinter import filedialog
        if self.busy_tool():
            messagebox.showinfo(APP_NAME, "Change the work folder when no job is running.")
            return
        d = filedialog.askdirectory(title="Work folder for temporary files - choose a folder on your fastest "
                                          "drive (SSD / NVMe)", parent=self)
        if not d:
            return
        d = os.path.join(d, "All In One Cinema 3D Deluxe temp") if os.path.basename(d) != "All In One Cinema 3D Deluxe temp" else d
        if self._apply_work_dir(d):
            self.settings_extra["work_dir"] = d
            self._save_settings()
            self.work_lbl.configure(text=d)
            self._log(f"📂 Work folder for temporary files: {d}")
        else:
            messagebox.showerror(APP_NAME, f"Can't use this folder:\n{d}")

    def _reset_work_dir(self):
        if self.busy_tool():
            return
        self.settings_extra.pop("work_dir", None)
        self._apply_work_dir(None)
        self._save_settings()
        self.work_lbl.configure(text=FOLDERS["temp"] + "  (default)")

    def _set_power(self):
        self.settings_extra["power_boost"] = bool(self.power_var.get())
        self._save_settings()

    def _set_trt(self):
        pass                         # (TensorRT removed)

    MM_NONE = "— none —"            # empty slot in the multi-model 3D picker

    def _build_multimodel(self, a, row):
        """Pick up to 3 depth models from the full list; they are run on every frame and combined
        (aligned to the first, weighted average) into one depth map. Can be saved as a profile."""
        s = self.settings
        head = ctk.CTkFrame(a, fg_color=CARD_2, corner_radius=10)
        head.grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(6, 4))
        self.mm_on = ctk.BooleanVar(value=bool(getattr(s, "blend_on", False)))
        ctk.CTkSwitch(head, text="Combine up to 3 depth models (multi-model 3D)", variable=self.mm_on,
                      progress_color=ACCENT, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._mm_state).pack(side="left", padx=12, pady=10)
        info_icon(head, "Runs 2 or 3 depth models on every frame and merges them into one depth map. "
                        "Model 1 is the reference (put the steadiest one first, e.g. Video Depth "
                        "Anything); the others are aligned to it and mixed in by weight to add detail and "
                        "a better sense of distance. Slower: each extra model adds its own processing "
                        "time.").pack(side="left")
        box = ctk.CTkFrame(a, fg_color="transparent")
        box.grid(row=row + 1, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 10))
        box.grid_columnconfigure(1, weight=1)
        names = [self.MM_NONE] + list(MODEL_INFO.keys())
        saved = list(getattr(s, "adv_blend", []) or [])
        if not saved:
            from .config import auto_blend
            saved = auto_blend(8)
        self.mm_rows = []
        for i in range(3):
            name, w = (saved[i] if i < len(saved) else (self.MM_NONE, 0))
            if name not in MODEL_INFO:
                name = self.MM_NONE
            mv = ctk.StringVar(value=name)
            wv = ctk.DoubleVar(value=float(w) or (50 if i == 0 else 25))
            ctk.CTkLabel(box, text=f"Model {i + 1}" + (" (reference)" if i == 0 else ""), text_color=MUTED,
                         font=ctk.CTkFont(size=12)).grid(row=i, column=0, sticky="w", pady=3)
            om = ctk.CTkOptionMenu(box, values=names if i else names[1:], variable=mv, width=330, height=28,
                                   fg_color=CARD_2, button_color=BORDER, button_hover_color=ACCENT,
                                   dynamic_resizing=False, command=lambda v: self._mm_state())
            om.grid(row=i, column=1, sticky="w", padx=(8, 8))
            wl = ctk.CTkLabel(box, text=f"{wv.get():.0f}%", width=44, text_color=TEXT)
            sl = ctk.CTkSlider(box, from_=5, to=100, number_of_steps=19, variable=wv, width=150,
                               button_color=ACCENT, progress_color=ACCENT,
                               command=lambda v, l=wl: (l.configure(text=f"{v:.0f}%"), self._mm_state()))
            sl.grid(row=i, column=2, sticky="e")
            wl.grid(row=i, column=3, sticky="e", padx=(6, 0))
            self.mm_rows.append((mv, wv, om, sl, wl))
        btns = ctk.CTkFrame(box, fg_color="transparent")
        btns.grid(row=3, column=0, columnspan=4, sticky="w", pady=(8, 0))
        ctk.CTkButton(btns, text="★ Auto best 3 for my GPU", width=190, height=30, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self._mm_auto).pack(side="left")
        ctk.CTkButton(btns, text="🛡 Titan 3D", width=110, height=30, fg_color="#b45309", hover_color="#92400e",
                      command=self._titan_3d).pack(side="left", padx=(8, 0))
        self.mm_name = ctk.CTkEntry(btns, width=200, height=30, placeholder_text="Profile name, e.g. My Cinema Mix")
        self.mm_name.pack(side="left", padx=(10, 6))
        ctk.CTkButton(btns, text="💾 Save as profile", width=140, height=30, fg_color=CARD_2,
                      hover_color=ACCENT, command=self._mm_save).pack(side="left")
        self.mm_note = ctk.CTkLabel(box, text="", text_color=MUTED, font=ctk.CTkFont(size=11),
                                    wraplength=560, justify="left")
        self.mm_note.grid(row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self._mm_state()

    def _mm_picks(self):
        picks, seen = [], set()
        for mv, wv, *_ in getattr(self, "mm_rows", []):
            n = mv.get()
            if n in MODEL_INFO and n not in seen:
                seen.add(n)
                picks.append([n, int(round(wv.get()))])
        return picks

    def _mm_state(self):
        on = bool(self.mm_on.get())
        for _, _, om, sl, _ in self.mm_rows:
            om.configure(state="normal" if on else "disabled")
            sl.configure(state="normal" if on else "disabled")
        picks = self._mm_picks()
        if not on:
            self.mm_note.configure(text="Off - the single model chosen in “Depth model” above is used.")
            return
        total = sum(w for _, w in picks) or 1
        mix = " + ".join(f"{n.split(' (')[0]} {w / total:.0%}" for n, w in picks)
        slow = sum(1 for n, _ in picks if MODEL_INFO[n].get("speed") in ("Slow", "Very slow"))
        self.mm_note.configure(
            text=f"Depth = {mix}.  About {len(picks)}x the depth time"
                 + (" (contains a slow model)" if slow else "") + ". This replaces the Depth model menu.")

    def _mm_auto(self):
        from .config import auto_blend
        vram = getattr(self.hw_profile, "vram_gb", 8) if self.hw_profile else 8
        picks = auto_blend(vram)
        for i, (mv, wv, _, _, wl) in enumerate(self.mm_rows):
            n, w = picks[i] if i < len(picks) else (self.MM_NONE, 25)
            mv.set(n)
            wv.set(w)
            wl.configure(text=f"{w:.0f}%")
        self.mm_on.set(True)
        self._mm_state()

    def _titan_3d(self):
        """Maximum-quality 3D: best 3-model blend, edge-aware + detail depth filters, clean edges,
        highest depth detail the GPU can take, Quality speed."""
        self._mm_auto()
        vram = getattr(self.hw_profile, "vram_gb", 8) if self.hw_profile else 8
        for k, v in (("d_guided", 0.5), ("d_detail", 0.25), ("d_temporal", 0.0)):
            if k in getattr(self, "dfilter_vars", {}):
                self.dfilter_vars[k].set(v)
        if hasattr(self, "occ_var"):
            self.occ_var.set(True)
        for v in ("studio_var", "aipaint_var", "softedge_var"):
            if hasattr(self, v):
                getattr(self, v).set(True)     # 🎬 all three studio stages + AI painting + soft edges
        self.depthres_var.set("700" if vram >= 10 else "518")
        self.speed_var.set("Quality")
        self.mm_note.configure(text="🛡 Titan 3D: " + self.mm_note.cget("text") + "  Edge-aware depth 50%, "
                                    "detail 25%, clean edges, depth detail " + self.depthres_var.get() +
                                    ", Quality speed. Slowest, best 3D.")

    def _mm_save(self):
        picks = self._mm_picks()
        if len(picks) < 2:
            messagebox.showinfo(APP_NAME, "Pick at least 2 different models to save a combined profile.")
            return
        name = self.mm_name.get().strip() or "My blend " + str(len(self.custom_models) + 1)
        self.custom_models[name] = picks
        self.model_menu.configure(values=self._model_values())
        self.model_var.set(CUSTOM_PREFIX + name)
        self._save_settings()
        self.mm_note.configure(text=f"✓ Saved as “{CUSTOM_PREFIX}{name}” - it is now in the Depth model menu "
                                    "and the Models & blending window.")

    # ------------------------------------------------------------ depth filters (advanced)
    DFILTERS = [
        ("d_guided", "Edge-aware depth", "Snaps depth edges to the real object outlines in the picture "
                                         "(guided filter). Fewer halos and 'cardboard' edges around people."),
        ("d_detail", "Depth detail boost", "Adds fine relief - faces, clothing folds, textures - by "
                                           "boosting small depth changes. Too high can look bumpy."),
        ("d_temporal", "Temporal depth smoothing", "Extra anti-flicker: blends each depth map with the "
                                                   "previous one inside a shot (reset at scene cuts). "
                                                   "Not needed with Video Depth Anything."),
    ]

    def _build_depth_filters(self, a, row):
        s = self.settings
        head = ctk.CTkFrame(a, fg_color=CARD_2, corner_radius=10)
        head.grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(6, 4))
        ctk.CTkLabel(head, text="Depth filters (advanced)", text_color=TEXT,
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=12, pady=10)
        ctk.CTkLabel(head, text="0 = off", text_color=MUTED, font=ctk.CTkFont(size=11)).pack(side="left")
        box = ctk.CTkFrame(a, fg_color="transparent")
        box.grid(row=row + 1, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 14))
        box.grid_columnconfigure(1, weight=1)
        self.dfilter_vars = {}
        for i, (key, text, tip) in enumerate(self.DFILTERS):
            lb = ctk.CTkFrame(box, fg_color="transparent")
            lb.grid(row=i, column=0, sticky="w", pady=3)
            ctk.CTkLabel(lb, text=text, text_color=MUTED, font=ctk.CTkFont(size=12)).pack(side="left")
            info_icon(lb, tip).pack(side="left", padx=4)
            v = ctk.DoubleVar(value=float(getattr(s, key, 0.0)))
            val = ctk.CTkLabel(box, text=f"{v.get():.0%}", width=44, text_color=TEXT)
            ctk.CTkSlider(box, from_=0, to=1, number_of_steps=20, variable=v, button_color=ACCENT,
                          progress_color=ACCENT, command=lambda x, l=val: l.configure(text=f"{x:.0%}")).grid(
                row=i, column=1, sticky="ew", padx=8)
            val.grid(row=i, column=2, sticky="e")
            self.dfilter_vars[key] = v

    # ------------------------------------------------------------ manual (expert) tuning
    INT_FIELDS = ("m_edge", "m_smooth", "m_window")
    MANUAL_SPEC = [
        # key, label, min, max, steps, format, help
        ("m_depth_pct", "Depth amount", 0.5, 7.0, 65, "{:.1f}% of width",
         "Total parallax between the nearest and farthest point. Normal≈2.2, Cinema≈3.2, Pop-Out≈4.4."),
        ("m_convergence", "Screen plane", 0.0, 1.0, 40, "{:.2f}",
         "Which depth sits exactly on the screen. Lower = more things pop OUT; higher = everything "
         "goes INTO the screen. 0.5-0.8 is typical."),
        ("m_popout_pct", "Pop-out limit", 0.0, 4.0, 40, "{:.1f}% of width",
         "Maximum out-of-screen parallax. Keep under 2.5% for comfortable viewing."),
        ("m_background_pct", "Background limit", 0.5, 4.0, 35, "{:.1f}% of width",
         "Maximum behind-screen parallax. Above ~2.5% can force your eyes to diverge on big screens."),
        ("m_gamma", "Depth curve", 0.5, 1.5, 20, "{:.2f}",
         "<1 spreads out the foreground (rounder faces/objects), >1 spreads out the background."),
        ("m_edge", "Edge sharpness", 0, 6, 6, "{:.0f}",
         "Grows foreground edges in the depth map so outlines stay crisp. Raise if you see halos/"
         "tearing around people; lower if edges look 'cut out'."),
        ("m_smooth", "Depth smoothing", 0, 6, 6, "{:.0f}",
         "Smooths depth noise. Higher = calmer, lower = more detail."),
        ("m_window", "Temporal stability", 1, 48, 47, "{:.0f} frames",
         "How many frames before/after are averaged for depth settings. Higher = steadier, "
         "lower = reacts faster to camera moves."),
        ("m_scene_sens", "Scene-cut sensitivity", 0.5, 2.0, 15, "{:.1f}×",
         "Raise if depth 'bleeds' across cuts; lower if depth jumps in the middle of a shot."),
    ]

    def _build_manual(self, a, row):
        s = self.settings
        self.manual_var = ctk.BooleanVar(value=s.manual)
        head = ctk.CTkFrame(a, fg_color=CARD_2, corner_radius=10)
        head.grid(row=row, column=0, columnspan=2, sticky="ew", padx=18, pady=(4, 4))
        ctk.CTkSwitch(head, text="Manual 3D tuning (expert)", variable=self.manual_var,
                      progress_color="#f59e0b", font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._toggle_manual).pack(side="left", padx=12, pady=10)
        info_icon(head, "Replaces the preset with your own values. Smart auto-adjust still scales depth "
                        "per scene if it is ON - turn it OFF for fully fixed settings. Use Preview to "
                        "check every change.").pack(side="left")
        ctk.CTkButton(head, text="Load preset values", width=140, height=28, corner_radius=8,
                      fg_color=BORDER, hover_color=ACCENT, command=self._load_preset_values).pack(
            side="right", padx=10)
        self.manual_frame = ctk.CTkFrame(a, fg_color="transparent")
        self.manual_frame.grid(row=row + 1, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 12))
        self.manual_frame.grid_columnconfigure(1, weight=1)
        self.manual_vars, self.manual_value_lbls, self.manual_sliders = {}, {}, []
        for i, (key, text, lo, hi, steps, fmt, tip) in enumerate(self.MANUAL_SPEC):
            box = ctk.CTkFrame(self.manual_frame, fg_color="transparent")
            box.grid(row=i, column=0, sticky="w", pady=4, padx=(0, 12))
            ctk.CTkLabel(box, text=text, text_color=MUTED, font=ctk.CTkFont(size=12)).pack(side="left")
            info_icon(box, tip).pack(side="left", padx=(4, 0))
            var = ctk.DoubleVar(value=getattr(s, key))
            val = ctk.CTkLabel(self.manual_frame, text=fmt.format(var.get()), width=110, anchor="e",
                               text_color=TEXT, font=ctk.CTkFont(size=12))
            sl = ctk.CTkSlider(self.manual_frame, from_=lo, to=hi, number_of_steps=steps, variable=var,
                               button_color="#f59e0b", progress_color="#f59e0b",
                               command=lambda v, l=val, f=fmt: l.configure(text=f.format(v)))
            sl.grid(row=i, column=1, sticky="ew")
            val.grid(row=i, column=2, sticky="e", padx=(8, 0))
            self.manual_vars[key] = var
            self.manual_value_lbls[key] = (val, fmt)
            self.manual_sliders.append(sl)
        self._toggle_manual()

    def _toggle_manual(self):
        on = bool(self.manual_var.get())
        for sl in self.manual_sliders:
            sl.configure(state="normal" if on else "disabled",
                         button_color="#f59e0b" if on else BORDER, progress_color="#f59e0b" if on else BORDER)

    def _load_preset_values(self):
        js = JobSettings(preset=getattr(self, "current_preset", "cinema"))
        js.manual_from_preset()
        for key, var in self.manual_vars.items():
            var.set(getattr(js, key))
            lbl, fmt = self.manual_value_lbls[key]
            lbl.configure(text=fmt.format(var.get()))

    def _on_close(self):
        vc = self.pages.get("color")
        if vc is not None and hasattr(vc, "shutdown"):
            vc.shutdown()
        for p in self.pages.values():
            if p.worker and p.worker.is_alive():
                p.stop_event.set()
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(APP_NAME, "A conversion is running. Stop it and quit?\n"
                                                 "(You can resume it later.)"):
                return
            self.stop_event.set()
        if self.fine_tuning():                         # 🌙 keep its place for next time (a few seconds)
            self.stop_finetune()
            self._ft_thread.join(timeout=30)
        self._save_settings()
        try:
            from . import blackbox
            blackbox.clean_exit()                      # 🛩 closed normally
        except Exception:
            pass
        try:
            from .learn_backup import backup           # 💾 learning backed up outside the program folder
            backup(log=lambda m: None, reason="program closed")
        except Exception:
            pass
        try:
            self.restore_freeup(force=True)            # ⚡ power plan back
        except Exception:
            pass
        try:
            from .safety_guard import GUARD
            GUARD.shutdown()
        except Exception:
            pass
        self.destroy()


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    from .license_terms import ensure                    # 📜 the license is agreed to before the first use
    if not ensure():
        return
    App().mainloop()


if __name__ == "__main__":
    main()
