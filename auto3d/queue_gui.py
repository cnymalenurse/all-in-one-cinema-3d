# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌙 Overnight queue window: many movies, each with a recipe, then sleep / shut down / phone push."""
import os
import queue
import threading
import time
from tkinter import filedialog, messagebox

import customtkinter as ctk

from .config import APP_NAME
from .jobqueue import AFTER, STEP_NAMES, STEP_ORDER, Job, after_queue, cancel_shutdown, describe, make_recipe, \
    notify_phone, run_queue
from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT, info_icon

BAD = "#ef4444"
VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".m4v", ".wmv", ".ts", ".m2ts", ".webm", ".mpg", ".mpeg", ".vob")
BUILTIN = {
    "Full remaster: Restore → Upscale → Colorize → Audio 5.1 → 3D": (["restore", "upscale", "color", "audio", "3d"],
                                                                      True),
    "B&W classic: Restore → Upscale → Colorize → 3D": (["restore", "upscale", "color", "3d"], True),
    "Old colour film: Restore → Upscale → 3D": (["restore", "upscale", "3d"], True),
    "Restore + Upscale (no 3D)": (["restore", "upscale"], True),
    "Just 3D": (["3d"], True),
}


class QueueWindow(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title(f"{APP_NAME} – Overnight queue")
        self.geometry("980x760")
        self.configure(fg_color=BG)
        self.transient(app)
        self.jobs, self.rows = [], {}
        self.msgs, self.stop, self.worker = queue.Queue(), threading.Event(), None
        ex = app.settings_extra
        self.saved = ex.setdefault("recipes", {})

        # ---- step 1: recipe
        c1 = self._card("1", "Choose a recipe",
                        "A recipe is a chain of tools using the settings you chose on those tabs. Built-in "
                        "recipes use the tabs' current settings; “Save as recipe” keeps a copy of them.")
        r = ctk.CTkFrame(c1, fg_color="transparent")
        r.pack(fill="x", padx=18, pady=(0, 12))
        self.recipe_var = ctk.StringVar(value=ex.get("last_recipe") if ex.get("last_recipe") in self._names()
                                        else list(BUILTIN)[0])
        self.recipe_menu = ctk.CTkOptionMenu(r, values=self._names(), variable=self.recipe_var, width=420,
                                             fg_color=CARD_2, button_color=BORDER, dynamic_resizing=False,
                                             command=lambda v: self._recipe_note())
        self.recipe_menu.pack(side="left")
        ctk.CTkButton(r, text="💾 Save tab settings as recipe…", width=220, fg_color=CARD_2, hover_color=ACCENT,
                      command=self._new_recipe).pack(side="left", padx=8)
        ctk.CTkButton(r, text="🗑", width=36, fg_color=CARD_2, hover_color=BAD,
                      command=self._delete_recipe).pack(side="left")
        self.recipe_lbl = ctk.CTkLabel(c1, text="", text_color=MUTED)
        self.recipe_lbl.pack(anchor="w", padx=18, pady=(0, 12))
        self._recipe_note()

        # ---- step 2: movies
        c2 = self._card("2", "Add movies", "Each movie gets the recipe that is selected when you add it.")
        b = ctk.CTkFrame(c2, fg_color="transparent")
        b.pack(fill="x", padx=18, pady=(0, 6))
        ctk.CTkButton(b, text="＋ Add videos", width=140, fg_color=ACCENT, command=self._add).pack(side="left")
        ctk.CTkButton(b, text="Clear list", width=100, fg_color=CARD_2, hover_color=BORDER,
                      command=self._clear).pack(side="left", padx=8)
        self.list = ctk.CTkScrollableFrame(c2, fg_color=CARD_2, corner_radius=10, height=220)
        self.list.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        # ---- step 3: when finished
        c3 = self._card("3", "When everything is finished", None)
        o = ctk.CTkFrame(c3, fg_color="transparent")
        o.pack(fill="x", padx=18, pady=(0, 6))
        self.after_var = ctk.StringVar(value=ex.get("queue_after", AFTER[0]))
        ctk.CTkSegmentedButton(o, values=AFTER, variable=self.after_var, selected_color=ACCENT).pack(side="left")
        self.keep_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(o, text="Keep in-between files", variable=self.keep_var).pack(side="left", padx=14)
        self.smart_var = ctk.BooleanVar(value=bool(ex.get("queue_smart", True)))
        ctk.CTkCheckBox(o, text="🔍 Best settings per video (Smart analyse)", variable=self.smart_var).pack(
            side="left", padx=6)
        p = ctk.CTkFrame(c3, fg_color="transparent")
        p.pack(fill="x", padx=18, pady=(4, 14))
        ctk.CTkLabel(p, text="📱 Phone notification topic", text_color=MUTED).pack(side="left")
        self.topic = ctk.CTkEntry(p, width=220, placeholder_text="e.g. michael-cinema3d-7421")
        if ex.get("ntfy_topic"):
            self.topic.insert(0, ex["ntfy_topic"])
        self.topic.pack(side="left", padx=6)
        ctk.CTkButton(p, text="Send test", width=90, fg_color=CARD_2, hover_color=BORDER,
                      command=self._test_push).pack(side="left")
        info_icon(p, "Free push notifications: install the 'ntfy' app on your phone, tap + and subscribe to "
                     "the same topic name you type here (make it long and unusual - anyone who knows the "
                     "name can read it). The program only sends a short 'queue finished: 3 done, 0 failed' "
                     "message - no file names.").pack(side="left", padx=4)

        # ---- start
        act = ctk.CTkFrame(self, fg_color="transparent")
        act.pack(fill="x", padx=16, pady=(4, 6))
        self.start_btn = ctk.CTkButton(act, text="🌙  Start queue", height=46, fg_color=ACCENT,
                                       font=ctk.CTkFont(size=15, weight="bold"), command=self._start)
        self.start_btn.pack(side="left", fill="x", expand=True)
        self.stop_btn = ctk.CTkButton(act, text="■ Stop", width=100, height=46, fg_color=CARD_2, hover_color=BAD,
                                      state="disabled", command=lambda: self.stop.set())
        self.stop_btn.pack(side="left", padx=8)
        self.status = ctk.CTkLabel(self, text="", text_color=MUTED, wraplength=920, justify="left")
        self.status.pack(anchor="w", padx=22, pady=(0, 12))
        self.after(150, self._poll)
        self.after(150, self.lift)

    # ------------------------------------------------------------ helpers
    def _card(self, num, title, sub):
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        c.pack(fill="x", padx=16, pady=(10, 0))
        h = ctk.CTkFrame(c, fg_color="transparent")
        h.pack(fill="x", padx=18, pady=(12, 6))
        ctk.CTkLabel(h, text=num, width=28, height=28, corner_radius=14, fg_color=ACCENT, text_color="white",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        ctk.CTkLabel(h, text=title, text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold")).pack(side="left",
                                                                                                    padx=10)
        if sub:
            ctk.CTkLabel(c, text=sub, text_color=MUTED, wraplength=900, justify="left",
                         font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18, pady=(0, 8))
        return c

    def _names(self):
        return list(BUILTIN) + ["★ " + n for n in self.saved]

    def _recipe(self, name):
        if name in BUILTIN:
            steps, bw = BUILTIN[name]
            return make_recipe(steps, {s: self.app.tool_settings(s) for s in steps}, bw)
        return self.saved.get(name[2:]) if name.startswith("★ ") else None

    def _recipe_note(self):
        name = self.recipe_var.get()
        if name in BUILTIN:
            steps, _ = BUILTIN[name]
            txt = " → ".join(STEP_NAMES[s] for s in steps) + "   (uses each tab's current settings)"
        else:
            rec = self._recipe(name) or {}
            txt = describe(rec) + "   (saved settings)"
        self.recipe_lbl.configure(text=txt)

    def _new_recipe(self):
        d = ctk.CTkToplevel(self)
        d.title("Save recipe")
        d.geometry("460x360")
        d.configure(fg_color=BG)
        d.transient(self)
        ctk.CTkLabel(d, text="Steps (run in this order):", text_color=TEXT,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=20, pady=(16, 6))
        vars_ = {}
        for s in STEP_ORDER:
            v = ctk.BooleanVar(value=True)
            ctk.CTkCheckBox(d, text=STEP_NAMES[s] + " – with the settings now on that tab", variable=v).pack(
                anchor="w", padx=28, pady=3)
            vars_[s] = v
        bw = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(d, text="Colorize only black & white movies", variable=bw).pack(anchor="w", padx=28,
                                                                                        pady=(10, 3))
        name = ctk.CTkEntry(d, width=380, placeholder_text="Recipe name, e.g. My classic remaster")
        name.pack(padx=20, pady=12)

        def save():
            steps = [s for s, v in vars_.items() if v.get()]
            n = name.get().strip()
            if not steps or not n:
                messagebox.showinfo(APP_NAME, "Pick at least one step and type a name.", parent=d)
                return
            self.saved[n] = make_recipe(steps, {s: self.app.tool_settings(s) for s in steps}, bw.get())
            self.app._save_settings()
            self.recipe_menu.configure(values=self._names())
            self.recipe_var.set("★ " + n)
            self._recipe_note()
            d.destroy()
        ctk.CTkButton(d, text="💾 Save recipe", fg_color=ACCENT, command=save).pack(pady=4)

    def _delete_recipe(self):
        n = self.recipe_var.get()
        if n.startswith("★ ") and messagebox.askyesno(APP_NAME, f"Delete recipe “{n[2:]}”?", parent=self):
            self.saved.pop(n[2:], None)
            self.app._save_settings()
            self.recipe_menu.configure(values=self._names())
            self.recipe_var.set(list(BUILTIN)[0])
            self._recipe_note()

    # ------------------------------------------------------------ jobs
    def _add(self):
        paths = filedialog.askopenfilenames(parent=self, title="Choose movies",
                                            filetypes=[("Videos", " ".join("*" + e for e in VIDEO_EXT))])
        name = self.recipe_var.get()
        rec = self._recipe(name)
        if not rec:
            return
        self.app.settings_extra["last_recipe"] = name
        for p in paths:
            job = Job(p, name, rec)
            self.jobs.append(job)
            f = ctk.CTkFrame(self.list, fg_color=CARD, corner_radius=8)
            f.pack(fill="x", padx=4, pady=3)
            ctk.CTkLabel(f, text=os.path.basename(p), text_color=TEXT, anchor="w",
                         font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=10, pady=(6, 0))
            st = ctk.CTkLabel(f, text=f"{describe(rec)}  ·  Waiting", text_color=MUTED, anchor="w",
                              font=ctk.CTkFont(size=11), wraplength=820, justify="left")
            st.pack(anchor="w", padx=10, pady=(0, 6))
            self.rows[id(job)] = (f, st)

    def _clear(self):
        if self.worker and self.worker.is_alive():
            return
        for f, _ in self.rows.values():
            f.destroy()
        self.jobs, self.rows = [], {}

    def _test_push(self):
        t = self.topic.get().strip()
        ok = notify_phone(t, "All In One Cinema 3D Deluxe", "Test notification - it works!",
                          log=lambda m: self.status.configure(text=m, text_color=BAD))
        if ok:
            self.status.configure(text="✓ Test sent - check your phone.", text_color=GOOD)

    def _start(self):
        if not self.jobs:
            messagebox.showinfo(APP_NAME, "Add at least one movie.", parent=self)
            return
        busy = self.app.busy_tool(pause_web=True)
        if busy:
            messagebox.showinfo(APP_NAME, f"{busy} is running - wait for it first.", parent=self)
            return
        from .safety_guard import GUARD                # 🎮 other programs busy on the graphics card?
        from .gpu_free_gui import ask as gpu_window
        if not GUARD.gpu_check(lambda t: messagebox.askyesno(APP_NAME, t, parent=self),
                               window=lambda u: gpu_window(self, u)):
            return
        ex = self.app.settings_extra
        ex["queue_after"] = self.after_var.get()
        ex["ntfy_topic"] = self.topic.get().strip()
        ex["queue_smart"] = bool(self.smart_var.get())
        self.app._save_settings()
        self.stop.clear()
        self.start_btn.configure(state="disabled", text="Working…")
        self.stop_btn.configure(state="normal")
        self.t0 = time.time()
        out_dir = self.app.output_dir.get().strip()

        def is_bw(p):
            from .vc_colorizer import is_black_and_white
            try:
                return is_black_and_white(p)
            except Exception:
                return True

        def work():
            res = run_queue(self.jobs, self.app.run_tool, log=self.app._log,
                            progress=__import__("auto3d.safety_guard", fromlist=["GUARD"]).GUARD.wrap(
                                lambda **k: self.msgs.put(("prog", k)), self.stop), stop=self.stop, out_dir=out_dir,
                            keep_between=bool(self.keep_var.get()),
                            on_update=lambda j: self.msgs.put(("job", j)), is_bw=is_bw,
                            smart=bool(self.smart_var.get()))
            self.msgs.put(("done", res))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, d = self.msgs.get_nowait()
                if kind == "job":
                    f, st = self.rows.get(id(d), (None, None))
                    if st is not None:
                        col = GOOD if d.status.startswith("✓") else BAD if d.status.startswith("✕") else ACCENT
                        st.configure(text=f"{describe(d.recipe)}  ·  {d.status}", text_color=col)
                elif kind == "prog":
                    if "stage" in d and "fraction" in d:
                        self.status.configure(text=f"{d['stage']}  {d['fraction']:.0%}", text_color=MUTED)
                elif kind == "done":
                    self._finished(*d)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(200, self._poll)

    def _finished(self, done, failed):
        self.start_btn.configure(state="normal", text="🌙  Start queue")
        self.stop_btn.configure(state="disabled")
        if self.stop.is_set():
            self.status.configure(text="Paused - press Start queue to continue.", text_color=MUTED)
            return
        outs = [j.output for j in self.jobs if j.output]
        notify_phone(self.topic.get().strip(), "All In One Cinema 3D Deluxe",
                     f"Queue finished: {done} done, {failed} failed.", log=self.app._log)
        from .jobpage import TaskCompleteDialog
        errs = [dict(name=os.path.basename(j.path), reason=j.status[2:], report=getattr(j, "report", None))
                for j in self.jobs if j.status.startswith("✕")]
        TaskCompleteDialog(self.app, "Overnight queue finished!", outs, failed=failed,
                           elapsed=time.time() - self.t0, errors=errs)
        action = self.after_var.get()
        if action != AFTER[0]:
            after_queue(action, log=self.app._log)
            if action == AFTER[2]:
                if messagebox.askyesno(APP_NAME, "The PC will shut down in 2 minutes.\n\nCancel the shutdown?",
                                       parent=self):
                    cancel_shutdown()
