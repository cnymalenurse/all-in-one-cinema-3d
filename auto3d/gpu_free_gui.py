# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎮 'Other programs are using your graphics card' window: each program with its own Close button.

Close = the normal way, like clicking its ✕ (taskkill without /F): the program can still ask you to save your work.
Only if it doesn't close, Force close appears (unsaved work in it is lost - you are asked first). Only YOUR
programs are listed - never Windows itself, services or the desktop - and nothing is closed unless you click."""
import os
import subprocess
import sys
import time

import customtkinter as ctk

from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
RED = "#ef4444"


def closable(pid):
    """Only programs of the signed-in user (no services / Windows parts) and never this program."""
    if pid in (os.getpid(), os.getppid()):
        return False
    try:
        import psutil
        p = psutil.Process(pid)
        me = psutil.Process().username()
        return p.username() == me and p.pid > 4
    except Exception:       # noqa
        return False


def ask_close(pid, run=None):
    """Ask the program to close the normal way (it may ask to save). -> True if the request was sent."""
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, timeout=10, creationflags=_NO_WINDOW))
    if sys.platform == "win32":
        r = run(["taskkill", "/PID", str(pid), "/T"])
        return getattr(r, "returncode", 1) == 0
    try:
        import signal
        os.kill(pid, signal.SIGTERM)
        return True
    except Exception:       # noqa
        return False


def force_close(pid):
    try:
        import psutil
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
        return True
    except Exception:       # noqa
        return False


def running(pid):
    try:
        import psutil
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:       # noqa
        return False


class GpuFreeWindow(ctk.CTkToplevel):
    """Modal window; .result is True when the job should start."""

    def __init__(self, master, users, title="All In One Cinema 3D Deluxe"):
        super().__init__(master)
        self.users, self.result = list(users), False
        self.title(f"{title} – 🎮 Graphics card")
        self.geometry("640x520")
        self.configure(fg_color=BG)
        try:
            self.transient(master)
            self.grab_set()
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="🎮  Other programs are using your graphics card", text_color=TEXT,
                     font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=16, pady=(14, 4))
        ctk.CTkLabel(c, wraplength=580, justify="left", text_color=MUTED, text=(
            "Closing them before a long job gives the AI the whole card - faster, and no 'graphics memory full' "
            "slow-downs. ✕ Close asks the program to close normally (it can still ask you to save). Nothing is "
            "closed unless you click.")).pack(anchor="w", padx=16)
        self.box = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12, height=260)
        self.box.pack(fill="both", expand=True, padx=16, pady=10)
        self.note = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=580, justify="left")
        self.note.pack(anchor="w", padx=16)
        b = ctk.CTkFrame(c, fg_color="transparent")
        b.pack(fill="x", padx=16, pady=(8, 14))
        ctk.CTkButton(b, text="▶  Start the job", width=160, height=38, fg_color=ACCENT,
                      font=ctk.CTkFont(size=14, weight="bold"), command=self._start).pack(side="right")
        ctk.CTkButton(b, text="Cancel", width=100, height=38, fg_color=CARD_2, command=self._cancel).pack(
            side="right", padx=8)
        ctk.CTkButton(b, text="✕ Close all listed", width=150, height=38, fg_color=CARD_2, hover_color=RED,
                      command=self._close_all).pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.rows = {}
        self._fill()

    def _fill(self):
        for w in self.box.winfo_children():
            w.destroy()
        self.rows = {}
        for u in self.users:
            r = ctk.CTkFrame(self.box, fg_color="transparent")
            r.pack(fill="x", pady=3)
            bits = []
            if u.get("mem", 0) >= 0.5:
                bits.append(f"{u['mem']:.1f} GB graphics memory")
            if u.get("busy", 0) >= 5:
                bits.append(f"{u['busy']}% busy")
            lbl = ctk.CTkLabel(r, text=f"{u['name']}  ·  " + ", ".join(bits), text_color=TEXT, anchor="w")
            lbl.pack(side="left", fill="x", expand=True, padx=(6, 0))
            ok = closable(u["pid"])
            btn = ctk.CTkButton(r, text="✕ Close" if ok else "(system)", width=110, fg_color=CARD,
                                hover_color=RED, state="normal" if ok else "disabled",
                                command=lambda u=u: self._close(u))
            btn.pack(side="right", padx=4)
            self.rows[u["pid"]] = (lbl, btn)

    def _mark(self, pid, text, colour=MUTED, button=None):
        lbl, btn = self.rows.get(pid, (None, None))
        if lbl is None:
            return
        lbl.configure(text=text, text_color=colour)
        if button is None:
            btn.configure(state="disabled", text="✓")
        else:
            btn.configure(state="normal", text=button[0], command=button[1], fg_color=RED)

    def _close(self, u, force=False):
        pid, name = u["pid"], u["name"]
        if force:
            from tkinter import messagebox
            if not messagebox.askyesno("Force close", f"Force-close {name}?\n\nAnything not saved in it is lost.",
                                       parent=self):
                return
            force_close(pid)
            self.after(800, lambda: self._check(u, forced=True))
            return
        if not ask_close(pid):
            self._mark(pid, f"{name} - didn't answer the close request", RED,
                       ("Force close", lambda: self._close(u, force=True)))
            return
        self._mark(pid, f"{name} - closing… (it may ask you to save)", MUTED, ("…", lambda: None))
        self._waited = time.time()
        self.after(1500, lambda: self._check(u))

    def _check(self, u, forced=False):
        pid, name = u["pid"], u["name"]
        if not running(pid):
            self._mark(pid, f"✓ {name} closed", ACCENT)
            self.note.configure(text="The graphics card memory is free again for the job.")
            return
        if forced:
            self._mark(pid, f"{name} could not be closed", RED)
            return
        if time.time() - getattr(self, "_waited", 0) < 12:          # it may be asking to save - give it time
            self.after(1500, lambda: self._check(u))
            return
        self._mark(pid, f"{name} is still open (maybe waiting for you to save)", RED,
                   ("Force close", lambda: self._close(u, force=True)))

    def _close_all(self):
        for u in self.users:
            if closable(u["pid"]) and running(u["pid"]):
                self._close(u)

    def _start(self):
        self.result = True
        self.destroy()

    def _cancel(self):
        self.result = False
        self.destroy()


def ask(master, users):
    """Show the window and wait -> True to start the job now."""
    w = GpuFreeWindow(master, users)
    try:
        master.wait_window(w)
    except Exception:
        pass
    return bool(w.result)

