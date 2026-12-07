# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📁 'Where should the finished video be saved?' - asked on every tab right after videos are added (and
again before Start if it was never answered), so a finished video can always be found later."""
import os

import customtkinter as ctk
from tkinter import filedialog

from .tutorial import ACCENT, CARD, CARD_2, MUTED, TEXT

SAME = ""                          # stored value meaning "next to each original video"
TAB_NAMES = {"restore": "Step 1 - Restore", "upscale": "Step 2 - Upscale", "color": "Step 3 - Colorize",
             "audio": "Step 4 - Audio", "3d": "Step 5 - 3D", "allinone": "All-in-One"}


def shown_folder(current, video):
    """The folder the popup starts with: the tab's current choice, else the video's own folder."""
    current = (current or "").strip()
    if current:
        return os.path.abspath(current)
    return os.path.dirname(os.path.abspath(video)) if video else ""


def accept_folder(text):
    """Check and create a typed/browsed folder. Returns (folder, error)."""
    text = os.path.expandvars(os.path.expanduser((text or "").strip().strip('"')))
    if not text:
        return None, "Please choose a folder for the finished video."
    if not os.path.isabs(text):
        return None, "Please choose a full folder path (for example D:\\Movies)."
    try:
        os.makedirs(text, exist_ok=True)
    except OSError as e:
        return None, f"That folder can't be used: {e}"
    if not os.access(text, os.W_OK):
        return None, "That folder can't be written to - please choose another one."
    return os.path.abspath(text), None


def finished_name_hint(video, step_letter):
    if not video:
        return ""
    base = os.path.splitext(os.path.basename(video))[0]
    return f"{base} {step_letter}".strip() if step_letter else base


class SaveFolderDialog(ctk.CTkToplevel):
    """Modal popup. .result is a folder path, or SAME for 'next to each original video'."""

    def __init__(self, master, tab_title, current, videos, step_letter=""):
        super().__init__(master)
        self.title("Where should the finished video be saved?")
        self.configure(fg_color=CARD)
        self.resizable(False, False)
        first = videos[0] if videos else ""
        start = shown_folder(current, first)
        self.same_dir = os.path.dirname(os.path.abspath(first)) if first else ""
        self.result = SAME if not (current or "").strip() else start
        self.folder = ctk.StringVar(value=start)

        ctk.CTkLabel(self, text="📁  Where should the finished video be saved?", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=22, pady=(18, 4))
        n = len(videos)
        what = os.path.basename(first) if n == 1 else f"{n} videos (first: {os.path.basename(first)})"
        hint = finished_name_hint(first, step_letter)
        ctk.CTkLabel(self, text=f"{tab_title}: you added {what}.\nChoose the folder for the finished "
                                f"video{'s' if n > 1 else ''} before processing starts, so you can "
                                "find {} later.".format("them" if n > 1 else "it")
                                + (f"\nIt will be named like:  {hint}" if hint else ""),
                     text_color=MUTED, justify="left", wraplength=620).pack(anchor="w", padx=22, pady=(0, 10))

        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=22)
        self.entry = ctk.CTkEntry(row, textvariable=self.folder, width=500, height=36)
        self.entry.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Browse…", width=100, height=36, fg_color=CARD_2,
                      command=self._browse).pack(side="left", padx=(8, 0))
        self.error = ctk.CTkLabel(self, text="", text_color="#ff7b72")
        self.error.pack(anchor="w", padx=22, pady=(4, 0))

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=22, pady=(6, 18))
        if self.same_dir:
            ctk.CTkButton(bar, text="Same folder as the video", height=38, fg_color=CARD_2,
                          command=self._same).pack(side="left")
        ctk.CTkButton(bar, text="✓  Save here", height=38, width=150, fg_color=ACCENT,
                      font=ctk.CTkFont(size=14, weight="bold"), command=self._ok).pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._ok)   # closing keeps (and confirms) the shown folder
        self.bind("<Return>", lambda e: self._ok())
        self.transient(master.winfo_toplevel())
        self.update_idletasks()
        top = master.winfo_toplevel()
        x = top.winfo_rootx() + max(0, (top.winfo_width() - self.winfo_width()) // 2)
        y = top.winfo_rooty() + max(0, (top.winfo_height() - self.winfo_height()) // 3)
        self.geometry(f"+{x}+{y}")
        self.lift()
        self.focus_force()
        try:
            self.grab_set()
        except Exception:       # noqa - another window holds the grab; still shown on top
            pass

    def _browse(self):
        d = filedialog.askdirectory(parent=self, title="Save the finished video to",
                                    initialdir=self.folder.get() or None)
        if d:
            self.folder.set(os.path.normpath(d))

    def _same(self):
        self.result = SAME
        self.destroy()

    def _ok(self):
        if self.same_dir and os.path.normcase(os.path.abspath(self.folder.get().strip() or ".")) == \
                os.path.normcase(self.same_dir) and self.result == SAME:
            self.destroy()                    # unchanged "next to the video" choice
            return
        folder, err = accept_folder(self.folder.get())
        if err:
            self.error.configure(text=err)
            return
        self.result = folder
        self.destroy()


def ask(master, tab_title, current, videos, step_letter=""):
    """Show the popup and wait. Returns the folder (or SAME). Never None: the user always ends up with a
    visible, confirmed save location."""
    dlg = SaveFolderDialog(master, tab_title, current, list(videos), step_letter)
    master.wait_window(dlg)
    return dlg.result
