# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎨 Colour models must be installed BEFORE colorizing - never downloaded in the middle of a job.

ensure(app, then): True if every colour model is installed (the caller carries on). Otherwise ask, install
them in this window (the same download_models.py the installer uses, "--colour-only": all colour models,
the face finder, and preparing them for this graphics card), and run then() only when that worked.
"""
import os
import subprocess
import sys
import threading

import customtkinter as ctk

from .config import APP_NAME
from .tutorial import ACCENT, BG, CARD, MUTED, TEXT


def _script():
    from .config import APP_DIR
    for p in (os.path.join(APP_DIR, "setup", "download_models.py"),
              os.path.join(APP_DIR, "installer", "download_models.py")):
        if os.path.exists(p):
            return p
    return None


def ensure(app, then=None, why="colorize"):
    from tkinter import messagebox
    from .colorize import missing_models
    try:
        miss = missing_models()
    except Exception:
        miss = []
    if not miss:
        return True                       # nothing to install - the caller just carries on
    if getattr(app, "_colour_installing", False):
        messagebox.showinfo(APP_NAME, "The colour models are being installed - please wait until that has "
                                      "finished.")
        return False
    gb = sum(g for _, g in miss)
    names = "\n".join(f"  • {n}" for n, _ in miss[:10]) + ("\n  …" if len(miss) > 10 else "")
    if not messagebox.askyesno(APP_NAME, (
            f"These colour models are not installed yet:\n\n{names}\n\n"
            "Colour models are installed beforehand - they are never downloaded while a video is being "
            f"colorized. Install them now (about {gb:.1f} GB, needs the internet)?\n\n"
            + ("The job starts by itself when they are installed." if then else ""))):
        return False
    InstallWindow(app, then)
    return False


class InstallWindow(ctk.CTkToplevel):
    def __init__(self, app, then=None):
        super().__init__(app)
        from .uiq import UIQueue
        self.app, self.then, self.ui = app, then, UIQueue(self)
        app._colour_installing = True
        self.title(f"{APP_NAME} – installing the colour models")
        self.geometry("760x460")
        self.configure(fg_color=BG)
        self.transient(app)
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="🎨  Installing the colour models", text_color=TEXT,
                     font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=16, pady=(12, 2))
        ctk.CTkLabel(c, text="All colour models and the face finder are downloaded and prepared for "
                             "your graphics card. Interrupted downloads continue where they stopped.",
                     text_color=MUTED, wraplength=700, justify="left").pack(anchor="w", padx=16)
        self.box = ctk.CTkTextbox(c, fg_color="#0a0c10", text_color="#b6bccd",
                                  font=ctk.CTkFont(family="Consolas", size=12))
        self.box.pack(fill="both", expand=True, padx=16, pady=10)
        self.status = ctk.CTkLabel(c, text="Starting…", text_color=ACCENT)
        self.status.pack(anchor="w", padx=16, pady=(0, 10))
        self.protocol("WM_DELETE_WINDOW", lambda: None)          # stays open until finished
        threading.Thread(target=self._run, daemon=True).start()

    def _line(self, t):
        self.box.insert("end", t + "\n")
        self.box.see("end")

    def _run(self):
        script = _script()
        code = 1
        if script is None:
            self.ui.put(lambda: self._line("download_models.py was not found - run Repair."))
        else:
            py = sys.executable.replace("pythonw.exe", "python.exe")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            from .config import FOLDERS
            env.setdefault("HF_HOME", FOLDERS["models"])
            try:
                p = subprocess.Popen([py, "-u", script, "--colour-only"], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                     env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in p.stdout:
                    t = line.rstrip()
                    self.ui.put(lambda t=t: (self._line(t), self.status.configure(text=t.strip()[:110])))
                code = p.wait()
            except Exception as e:      # noqa
                self.ui.put(lambda e=e: self._line(f"Could not start the installer: {e}"))
        self.ui.put(lambda: self._done(code == 0))

    def _done(self, ok):
        from tkinter import messagebox
        self.app._colour_installing = False
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        if ok:
            self.status.configure(text="✓ All colour models are installed.")
            self.after(800, self.destroy)
            if self.then:
                self.app.after(900, self.then)
        else:
            self.status.configure(text="⚠ Some colour models could not be installed - see above.")
            messagebox.showwarning(APP_NAME, "Some colour models could not be installed (see the window).\n\n"
                                             "Check the internet connection (VPN / firewall / antivirus web "
                                             "filter), then try again or run download_models.bat.", parent=self)
