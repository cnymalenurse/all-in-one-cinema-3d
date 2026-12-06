# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📜 The program's license (LICENSE.md in the program folder): shown and agreed to before the first use, and again
when its text changes. The agreement (license version, date, program version) is kept in settings\\license.json.
Declining closes the program without changing anything."""
import json
import os
import time

from .config import APP_DIR, APP_VERSION, FOLDERS

LICENSE_VERSION = "1.1"
AUTHOR = "Michael Curkendall"
SHORT = ("All In One Cinema 3D Deluxe – Free Use License. Copyright © 2026 Michael Curkendall. Free of charge – it must "
         "never be bought or sold. Forks and improvements are welcome, free of charge and under the same license.")


def path():
    return os.path.join(APP_DIR, "LICENSE.md")


def text():
    try:
        with open(path(), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return SHORT + "\n\n(The full license, LICENSE.md, is missing from the program folder - it is on the " \
                       "program's GitHub page.)"


def _file():
    return os.path.join(FOLDERS["settings"], "license.json")


def accepted():
    try:
        with open(_file(), encoding="utf-8") as f:
            return json.load(f).get("license") == LICENSE_VERSION
    except (OSError, ValueError):
        return False


def accept():
    os.makedirs(FOLDERS["settings"], exist_ok=True)
    with open(_file(), "w", encoding="utf-8") as f:
        json.dump({"license": LICENSE_VERSION, "agreed": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "program": APP_VERSION}, f, indent=1)


def plain(md):
    """LICENSE.md -> readable plain text for the window."""
    out = []
    for line in md.splitlines():
        s = line.replace("**", "").replace("*", "")
        if s.startswith("#"):
            s = s.lstrip("#").strip().upper() if s.startswith("# ") else s.lstrip("#").strip()
        if s.startswith("> "):
            s = s[2:]
        if s.strip() == "---":
            s = ""
        out.append(s)
    return "\n".join(out)


def ensure(window=None):
    """Before the program opens: True if the license is (or now is) agreed to, False if declined."""
    if accepted():
        return True
    agreed = (window or show_window)()
    if agreed:
        accept()
    return bool(agreed)


def show_window(master=None):
    """The agreement window: the whole license, '☑ I have read…', I agree / I do not agree. -> bool"""
    import customtkinter as ctk
    own = master is None
    win = ctk.CTk() if own else ctk.CTkToplevel(master)
    res = {"ok": False}
    win.title("📜 License agreement – All In One Cinema 3D Deluxe")
    win.geometry("860x700")
    ctk.CTkLabel(win, text="📜 Please read and agree to the license before using the program",
                 font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=18, pady=(14, 2))
    ctk.CTkLabel(win, text="It is free of charge and must never be bought or sold. Forks and improvements are "
                           "welcome under the same license.", text_color="gray").pack(anchor="w", padx=18)
    box = ctk.CTkTextbox(win, wrap="word", font=ctk.CTkFont(size=13))
    box.pack(fill="both", expand=True, padx=18, pady=10)
    box.insert("1.0", plain(text()))
    box.configure(state="disabled")
    read = ctk.BooleanVar(value=False)
    row = ctk.CTkFrame(win, fg_color="transparent")
    row.pack(fill="x", padx=18, pady=(0, 14))
    agree = ctk.CTkButton(row, text="✓ I agree", width=160, height=40, state="disabled",
                          command=lambda: (res.update(ok=True), win.destroy()))

    def toggled():
        agree.configure(state="normal" if read.get() else "disabled")
    ctk.CTkCheckBox(row, text="I have read the license and agree to all of its terms", variable=read,
                    command=toggled).pack(side="left")
    agree.pack(side="right")
    ctk.CTkButton(row, text="I do not agree (close)", width=180, height=40, fg_color="gray30",
                  command=win.destroy).pack(side="right", padx=8)
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    if own:
        win.mainloop()
    else:
        try:
            win.grab_set()
        except Exception:
            pass
        master.wait_window(win)
    return res["ok"]


def window(master):
    """📜 Read the license any time (ⓘ About / ☰ Tools / Help) - read only."""
    import customtkinter as ctk
    win = ctk.CTkToplevel(master)
    win.title("📜 License – All In One Cinema 3D Deluxe")
    win.geometry("860x700")
    box = ctk.CTkTextbox(win, wrap="word", font=ctk.CTkFont(size=13))
    box.pack(fill="both", expand=True, padx=14, pady=14)
    box.insert("1.0", plain(text()))
    box.configure(state="disabled")
    ctk.CTkButton(win, text="Close", width=120, command=win.destroy).pack(pady=(0, 12))
    return win
