# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Shared building blocks for the tool pages (Colorize, Restore, Upscale):
queue + preview + progress + save-to, chaining to other tools, and the
'what next?' prompt with step-by-step guidance."""
import os
import queue
import sys
import threading
import time
import traceback
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from .config import APP_NAME, FOLDERS, MAX_SIZE_GB, MIN_SIZE_GB
from .gui import (row_done, ACCENT, ACCENT_HOVER, BAD, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT, VIDEO_EXT, Card,
                  QueueRow, fmt_time)
from .tutorial import info_icon

# what each tool is called + how to guide the user there
TOOLS = {
    "3d": dict(name="3D Converter", icon="🎬", verb="convert it to 3D", button="▶  Convert to 3D",
               steps=["Your video has been added to the movie list (step 1, on the left).",
                      "Choose a 3D effect in step 2 - Cinema 3D is a great start.",
                      "Check “Save finished movies to” next to the Convert button.",
                      "Press  ▶ Convert to 3D  (or press “Start now” below)."]),
    "color": dict(name="Colorizer", icon="🎨", verb="colorize it", button="🎨  Colorize",
                  steps=["Your video has been added to the list (step 1, on the left).",
                         "Press “🎨 Compare 12 styles” and pick the colorization look you like best.",
                         "Turn on “Also convert to 3D when finished” if you want a 3D version too.",
                         "Press  🎨 Colorize  (or press “Start now” below)."]),
    "restore": dict(name="Smart Restore", icon="🧹", verb="restore it", button="🧹  Restore",
                    steps=["Your video has been added to the list (step 1, on the left).",
                           "Leave “Automatic” on - the film is analysed and everything is chosen for you.",
                           "Press 👁 Preview to compare before / after.",
                           "Press  🧹 Restore  (or press “Start now” below)."]),
    "allinone": dict(name="All-in-One remaster", icon="✨", verb="remaster it", button="✨  Remaster",
                     steps=["Your video has been added to the list (step 1, on the left).",
                            "Choose which steps to run (restore, stabilise, colorize, upscale).",
                            "Pick the final resolution and file size.",
                            "Press  ✨ Remaster  (or press “Start now” below)."]),
    "audio": dict(name="Audio", icon="🔊", verb="restore its sound", button="🔊  Restore & upmix sound",
                  steps=["Your video has been added to the list (step 1, on the left).",
                         "Leave 'Automatic' on and choose 5.1 surround if you have a home theater.",
                         "Press 👁 Preview, then ▶ Before / ▶ After to listen.",
                         "Press  🔊 Restore & upmix sound  (or press “Start now” below)."]),
    "upscale": dict(name="Upscale & Clean", icon="⬆", verb="upscale it", button="⬆  Upscale",
                    steps=["Your video has been added to the list (step 1, on the left).",
                           "Pick the target resolution and the AI model (live action or cartoon).",
                           "Press 👁 Preview to compare before / after.",
                           "Press  ⬆ Upscale  (or press “Start now” below)."]),
}


class CoachDialog(ctk.CTkToplevel):
    """Step-by-step instructions shown after sending a video to another tool."""

    def __init__(self, app, tool, count, on_start):
        super().__init__(app)
        t = TOOLS[tool]
        self.title(f"{t['icon']}  Next: {t['name']}")
        self.geometry("560x420")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(app)
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=18, pady=18)
        ctk.CTkLabel(card, text=f"{t['icon']}  Let's {t['verb']}", text_color=TEXT,
                     font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", padx=22, pady=(18, 2))
        ctk.CTkLabel(card, text=f"{count} video{'s' if count > 1 else ''} sent to the {t['name']} page. "
                                f"Here's how to finish:", text_color=MUTED).pack(anchor="w", padx=22, pady=(0, 10))
        for i, step in enumerate(t["steps"], 1):
            r = ctk.CTkFrame(card, fg_color="transparent")
            r.pack(fill="x", padx=22, pady=4)
            ctk.CTkLabel(r, text=str(i), width=26, height=26, corner_radius=13, fg_color=ACCENT,
                         text_color="white", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", anchor="n")
            ctk.CTkLabel(r, text=step, text_color=TEXT, wraplength=430, justify="left").pack(
                side="left", padx=10)
        b = ctk.CTkFrame(card, fg_color="transparent")
        b.pack(fill="x", padx=22, pady=(16, 18), side="bottom")

        def start():
            self.destroy()
            on_start()
        ctk.CTkButton(b, text="▶  Start now with these settings", height=40, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, font=ctk.CTkFont(size=14, weight="bold"),
                      command=start).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(b, text="I'll adjust settings first", height=40, fg_color=CARD_2, hover_color=BORDER,
                      command=self.destroy).pack(side="left", padx=(8, 0))
        self.after(150, self.lift)
        self.after(200, self.focus_force)


def _fmt_dur(sec):
    """⏱ A processing time: 0D 01H 23M 45S (timefmt.py)."""
    from .timefmt import dhms
    return dhms(max(sec or 0, 0))


class TaskCompleteDialog(ctk.CTkToplevel):
    """Pop-up shown when a tab finishes: what was made, how long it took, any failures, plus
    buttons to open the folder and (if useful) go straight on to the next tool in the workflow."""

    def __init__(self, app, title, outputs, failed=0, elapsed=None, options=(), test=False, errors=(),
                 videos=True, note="", retry=None):
        super().__init__(app)
        try:                                             # 🧹 the job's leftover scratch files go (in the background)
            from .cleanup import later
            later(app)
        except Exception:       # noqa
            pass
        self._app, self._retry = app, retry
        errors = list(errors or [])
        failed = max(failed, len(errors))
        from .uiq import UIQueue
        self.ui = UIQueue(self)       # thread-safe screen updates
        self.title(f"{APP_NAME} – task complete")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(app)
        ok = bool(outputs)
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1,
                            border_color=GOOD if ok else BAD)
        card.pack(fill="both", expand=True, padx=18, pady=18)
        head = ("🧪  Quick test complete" if test else f"✓  {title} - success!" if not failed else
                f"⚠  {title} - with errors") if ok else "✕  The job did not finish - see the Errors tab"
        ctk.CTkLabel(card, text=head, text_color=GOOD if ok and not failed else "#f59e0b" if ok else BAD,
                     font=ctk.CTkFont(size=21, weight="bold")).pack(anchor="w", padx=22, pady=(18, 2))
        noun = "video" if videos else "item"
        info = f"{len(outputs)} {noun}{'s' if len(outputs) != 1 else ''} finished" if videos or not note else note
        if failed:
            info += f"  ·  {failed} failed"
        if elapsed:
            info += f"  ·  ⏱ took {_fmt_dur(elapsed)}"
        ctk.CTkLabel(card, text=info, text_color=TEXT, font=ctk.CTkFont(size=13)).pack(anchor="w", padx=22)
        body = card
        if failed:                                        # ✓ Finished / ✕ Errors tabs
            tv = ctk.CTkTabview(card, height=220, fg_color=CARD_2, segmented_button_selected_color=ACCENT)
            tv.pack(fill="x", padx=18, pady=(8, 0))
            t_ok = tv.add(f"✓ Finished ({len(outputs)})")
            t_err = tv.add(f"✕ Errors ({failed})")
            tv.set(f"✕ Errors ({failed})")
            body = t_ok
            self._errors_tab(t_err, errors, failed)
        if outputs and videos:
            names = "\n".join("• " + os.path.basename(o) for o in outputs[:5]) + \
                    (f"\n• …and {len(outputs) - 5} more" if len(outputs) > 5 else "")
            ctk.CTkLabel(body, text=names, text_color=MUTED, justify="left", wraplength=560).pack(
                anchor="w", padx=22, pady=(8, 0))
            ctk.CTkLabel(body, text="Saved in: " + os.path.dirname(outputs[0]), text_color=MUTED,
                         font=ctk.CTkFont(size=11), wraplength=560, justify="left").pack(anchor="w", padx=22,
                                                                                          pady=(4, 0))
        elif failed and not outputs:
            ctk.CTkLabel(body, text="Nothing was finished.", text_color=MUTED).pack(anchor="w", padx=22, pady=8)
        if outputs and videos and not test:              # 🖼 a picture of the finished movie + ▶ Play
            th = ctk.CTkFrame(body, fg_color="transparent")
            th.pack(anchor="w", padx=22, pady=(8, 0))
            self.thumb = ctk.CTkLabel(th, text="", width=320, height=1)
            self.thumb.pack(side="left")
            ctk.CTkButton(th, text="▶ Play", width=90, height=34, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                          command=lambda: self._open(outputs[0])).pack(side="left", padx=10)
            try:                                          # ↶ undo a repair made to the finished movie
                from . import versions
                prev = versions.for_file(outputs[0])
                if prev:
                    ub = ctk.CTkButton(th, text="↶ Restore the old version", height=34, fg_color=CARD_2,
                                       hover_color=BORDER)
                    ub.configure(command=lambda e=prev[-1], b_=ub: (versions.restore(e, log=getattr(
                        app, "_log", print)), b_.configure(text="↶ Old version restored", state="disabled")))
                    ub.pack(side="left")
            except Exception:       # noqa
                pass
            threading.Thread(target=self._load_thumb, args=(outputs[0],), daemon=True).start()
        if test and ok:
            ctk.CTkLabel(card, text="Happy with the look? Press Start to process the whole video.",
                         text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=22,
                                                                                           pady=(10, 0))
        options = [o for o in options if o in TOOLS] if ok and not test and videos else []
        if options:
            q = " or ".join(TOOLS[o]["verb"] for o in options)
            ctk.CTkLabel(card, text=f"Next step in the workflow: would you like to {q} now?", text_color=TEXT,
                         font=ctk.CTkFont(size=14, weight="bold"), wraplength=560, justify="left").pack(
                anchor="w", padx=22, pady=(14, 4))
        b = ctk.CTkFrame(card, fg_color="transparent")
        b.pack(fill="x", padx=22, pady=(14, 18))
        for o in options:
            t = TOOLS[o]
            ctk.CTkButton(b, text=f"{t['icon']}  Yes, {t['verb']}", height=40, fg_color=ACCENT,
                          hover_color=ACCENT_HOVER, font=ctk.CTkFont(size=13, weight="bold"),
                          command=lambda o=o: self._go(app, o, outputs)).pack(side="left", padx=(0, 8))
        ctk.CTkButton(b, text="OK", width=90, height=40, fg_color=GOOD if not options else CARD_2,
                      hover_color=BORDER, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self.destroy).pack(side="right")
        if outputs and (videos or os.path.isdir(outputs[0])):
            ctk.CTkButton(b, text="📂 Open folder", width=130, height=40, fg_color=CARD_2, hover_color=BORDER,
                          command=lambda: self._open(outputs[0] if os.path.isdir(outputs[0])
                                                     else os.path.dirname(outputs[0]))).pack(side="right", padx=8)
        from . import sounds
        sounds.play("done" if ok and not failed else "error")
        # 🔎 automatic check of the finished file(s)
        self.check_lbl = None
        if ok and videos and getattr(app, "settings_extra", {}).get("check_output", True):
            self.check_lbl = ctk.CTkLabel(card, text="🔎 Checking the finished file…", text_color=MUTED,
                                          justify="left", wraplength=560, font=ctk.CTkFont(size=12))
            self.check_lbl.pack(anchor="w", padx=22, pady=(0, 8), before=b)
            threading.Thread(target=self._check, args=(app, list(outputs[:5]), test), daemon=True).start()
        if ok and not test and outputs and videos:       # 📦 the final step: size / MP4 or MKV - asked first
            ctk.CTkButton(b, text="📦 Final step…", width=130, height=40, fg_color=CARD_2, hover_color=BORDER,
                          command=lambda: app.open_final_step(list(outputs))).pack(side="right", padx=(0, 8))

            def _offer():
                try:
                    from .finish_gui import offer
                    offer(app, list(outputs))
                except Exception:       # noqa
                    pass
            self.after(900, _offer)
        snd = ctk.CTkFrame(card, fg_color="transparent")
        snd.pack(fill="x", padx=22, pady=(0, 12))
        self.snd_var = ctk.BooleanVar(value=sounds.ENABLED)
        ctk.CTkCheckBox(snd, text="🔔 Play a sound when a job finishes", variable=self.snd_var,
                        command=lambda: self._sound(app)).pack(side="left")
        self.after(150, self._front)

    def _load_thumb(self, path):
        """A frame from a tenth of the way into the finished movie (in the background)."""
        try:
            from PIL import Image
            from . import ffmpeg_io as fio
            info = fio.probe(path)
            fr = fio.read_frame_at(info, max(1.0, info.duration * 0.1))
            if fr is None:
                return
            im = Image.fromarray(fr)
            im.thumbnail((320, 180))

            def show():
                try:
                    ci = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
                    self._thumb_img = ci
                    self.thumb.configure(image=ci, height=im.height)
                except Exception:
                    pass
            self.ui.put(show)
        except Exception:       # noqa
            pass

    def _send_report(self, path):
        """Open a local report for review; never upload it through learning sharing."""
        os.startfile(path)
        messagebox.showinfo("Local error report", "Review this report and remove personal information "
                            "before sharing it yourself. No report was uploaded.")

    def _errors_tab(self, tab, errors, failed):
        """✕ Each failed video: why (in plain words) and its 📄 error report - everything needed to repair it."""
        from . import error_report as ER
        box = ctk.CTkScrollableFrame(tab, fg_color="transparent", height=150)
        box.pack(fill="both", expand=True)
        for e in errors:
            r = ctk.CTkFrame(box, fg_color=CARD, corner_radius=8)
            r.pack(fill="x", pady=3)
            ctk.CTkLabel(r, text=f"✕ {e.get('name', '')}", text_color=BAD,
                         font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=10, pady=(6, 0))
            ctk.CTkLabel(r, text=e.get("reason", ""), text_color=TEXT, wraplength=520, justify="left").pack(
                anchor="w", padx=10)
            btns = ctk.CTkFrame(r, fg_color="transparent")
            btns.pack(anchor="w", padx=10, pady=(4, 8))
            from . import fixes
            kind = fixes.classify(e.get("reason", ""))
            note = ctk.CTkLabel(r, text="", text_color="#22c55e", wraplength=520, justify="left")
            if kind:                                      # 🛠 the one-click fix for this kind of problem
                ctk.CTkButton(btns, text=f"🛠 Try the fix: {fixes.label(kind)}", height=28, fg_color=ACCENT,
                              hover_color=BORDER, command=lambda k=kind, v=e.get("video", ""), n=note: (
                                  n.configure(text=fixes.run(k, self._app, v, self._retry)),
                                  n.pack(anchor="w", padx=10, pady=(0, 6)))).pack(side="left", padx=(0, 6))
            if self._retry is not None:
                ctk.CTkButton(btns, text="🔁 Try again", width=110, height=28, fg_color=CARD_2, hover_color=BORDER,
                              command=lambda: (self.destroy(), self._retry())).pack(side="left", padx=(0, 6))
            if e.get("report"):
                ctk.CTkButton(btns, text="📄 Open the error report", width=180, height=28, fg_color=CARD_2,
                              hover_color=BORDER, command=lambda p=e["report"]: ER.open_path(p)).pack(side="left")
                ctk.CTkButton(btns, text="Review local report", width=230, height=28, fg_color=CARD_2,
                              hover_color=BORDER, command=lambda p=e["report"]: self._send_report(p)).pack(
                    side="left", padx=6)
        if failed > len(errors):
            ctk.CTkLabel(box, text=f"{failed - len(errors)} more - see the log.", text_color=MUTED).pack(anchor="w")
        ctk.CTkLabel(tab, text="Each error report has everything needed to repair the problem later - send it to "
                               "Claude.", text_color=MUTED, font=ctk.CTkFont(size=11), wraplength=540).pack(
            anchor="w", pady=(4, 0))
        ctk.CTkButton(tab, text="📂 All error reports", width=160, height=28, fg_color=CARD_2, hover_color=BORDER,
                      command=lambda: ER.open_path(ER.report_dir())).pack(anchor="w", pady=(4, 0))

    def _check(self, app, outputs, test):
        from .outcheck import check, source_for
        lines, all_ok = [], True
        for o in outputs:
            try:
                ok, msgs = check(o, source_for(app, o), test=test)
            except Exception as e:      # noqa
                ok, msgs = True, [f"(check skipped: {type(e).__name__})"]
            all_ok &= ok
            name = os.path.basename(o)
            try:
                app._log(f"🔎 {name}: " + ("OK" if ok else "problems found") + " - " + "; ".join(msgs))
            except Exception:
                pass
            if not ok:
                lines.append(f"{name}:\n  " + "\n  ".join(m for m in msgs if m.startswith("⚠")))
        text = "🔎 Finished file checked: length, sound, sync, picture - all OK ✓" if all_ok else \
            "🔎 The check found something to look at:\n" + "\n".join(lines)

        def show():
            try:
                if self.check_lbl is not None and self.winfo_exists():
                    self.check_lbl.configure(text=text, text_color=GOOD if all_ok else "#f59e0b")
            except Exception:
                pass
        try:
            self.ui.put(show)
        except Exception:
            pass

    def _sound(self, app):
        from . import sounds
        sounds.ENABLED = bool(self.snd_var.get())
        try:
            app.settings_extra["sound"] = sounds.ENABLED
            app._save_settings()
        except Exception:
            pass
        if sounds.ENABLED:
            sounds.play("done")

    def _front(self):
        try:
            self.lift()
            self.attributes("-topmost", True)
            self.after(400, lambda: self.attributes("-topmost", False))
            self.focus_force()
        except Exception:
            pass

    @staticmethod
    def _open(folder):
        try:
            if sys.platform == "win32":
                os.startfile(folder)
        except OSError:
            pass

    def _go(self, app, tool, outputs):
        self.destroy()
        app.send_to(tool, outputs)


class NextStepDialog(ctk.CTkToplevel):
    """'Finished! Would you like to ...?' prompt."""

    def __init__(self, app, done_label, outputs, options):
        super().__init__(app)
        self.title(f"{APP_NAME} – finished")
        self.geometry("580x330")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(app)
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=18, pady=18)
        ctk.CTkLabel(card, text=f"✓  {done_label}", text_color=GOOD,
                     font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", padx=22, pady=(18, 4))
        names = "\n".join("• " + os.path.basename(o) for o in outputs[:4]) + \
                (f"\n• …and {len(outputs) - 4} more" if len(outputs) > 4 else "")
        ctk.CTkLabel(card, text=names, text_color=MUTED, justify="left").pack(anchor="w", padx=22)
        q = " or ".join(TOOLS[o]["verb"] for o in options)
        ctk.CTkLabel(card, text=f"Would you like to {q} now using All In One Cinema 3D Deluxe?", text_color=TEXT,
                     font=ctk.CTkFont(size=14, weight="bold"), wraplength=500, justify="left").pack(
            anchor="w", padx=22, pady=(14, 10))
        b = ctk.CTkFrame(card, fg_color="transparent")
        b.pack(fill="x", padx=22, pady=(0, 18), side="bottom")
        for o in options:
            t = TOOLS[o]
            ctk.CTkButton(b, text=f"{t['icon']}  Yes, {t['verb']}", height=40, fg_color=ACCENT,
                          hover_color=ACCENT_HOVER, font=ctk.CTkFont(size=13, weight="bold"),
                          command=lambda o=o: self._go(app, o, outputs)).pack(side="left", padx=(0, 8))
        ctk.CTkButton(b, text="No, thanks", height=40, fg_color=CARD_2, hover_color=BORDER,
                      command=self.destroy).pack(side="right")
        self.after(150, self.lift)
        self.after(200, self.focus_force)

    def _go(self, app, tool, outputs):
        self.destroy()
        app.send_to(tool, outputs)


class JobPage(ctk.CTkFrame):
    """Base page. Subclasses set the class attributes and implement the hooks."""
    KEY = "tool"
    ACCENT = ACCENT
    HOVER = ACCENT_HOVER
    ADD_TITLE = "Add videos"
    HINT = "Drop videos here\nor click “Add videos”"
    START = "Start"
    DONE_LABEL = "Finished"
    SUFFIX = "Processed"
    STEP = ""                 # 🏷 step tab ('restore', 'upscale', ...): its letter is added to the title
    PREVIEW_TITLE = "Before / after preview"
    NEXT_OPTIONS = ("3d",)
    MAX_GB = MAX_SIZE_GB
    DEFAULT_GB = 5.0          # best quality inside each tool's size limit

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        from .uiq import UIQueue
        self.ui = UIQueue(self)       # thread-safe screen updates
        self.app = app
        self.rows, self.msgs = [], queue.Queue()
        self.worker, self.stop_event = None, threading.Event()
        self.progress_hook = self.done_hook = None      # ▶ automatic process (Colorize)
        self.preview_images = None
        self.out_dir = ctk.StringVar(value=app.settings_extra.get(self.KEY + "_output_dir") or FOLDERS["output"])
        self.saved = app.settings_extra.get(self.KEY, {})
        self._build()
        self.after(100, self._poll)

    # ---------------------------------------------------------- hooks
    def build_settings(self, left):
        raise NotImplementedError

    def build_action_extras(self, act):
        """Extra buttons next to Start (e.g. Colorize: ✋ My settings)."""

    def collect(self):
        raise NotImplementedError

    def engine(self, settings, log, progress, stop):
        raise NotImplementedError

    def chain(self, settings):
        """Tools to run automatically after this one, e.g. ["color", "3d"]."""
        return []

    def planned_ops(self, settings):
        """Operations expected for one video (shown as 'waiting' rows); more appear automatically."""
        return []

    def after_row_done(self, row, settings, out):
        """Called (in the worker) after a video finished successfully - not after a quick test."""

    def row_settings(self, settings, row):
        """Per-video settings: 🔍 Smart analyse results (and e.g. the Upscale popup); 🤖 Auto size: the video's
        own recommended file size, otherwise the slider's size."""
        import copy
        o = getattr(row, "smart_o", None)
        s = copy.deepcopy(settings)
        if o and not hasattr(s, "automatic_settings"):
            from .smart import merge
            s = merge(s, o, getattr(self, "_smart_snap", None))
        s = self.apply_size(s, row)
        from .speed_profile import apply
        return apply(s, self.KEY, getattr(self, "_speed_opt_job", False))

    def apply_size(self, s, row):
        if not hasattr(s, "target_size_gb") or not getattr(self, "SHOW_SIZE", True):
            return s
        if getattr(self, "auto_size_var", None) is not None and self.auto_size_var.get():
            gb, _ = self.recommended_size(row, s)
            if gb is not None:
                s.target_size_gb = gb
                return s
        if getattr(self, "size_var", None) is not None:
            s.target_size_gb = round(float(self.size_var.get()), 1)
        return s

    # ---------------------------------------------------------- 🔍 smart analyse
    SMART_KEY = None          # app tab key used for recommendations (None = page has no smart support)

    def _smart_key(self):
        return self.SMART_KEY or {"colorize": "color"}.get(self.KEY, self.KEY)

    def smart(self, rows=None, auto=False):
        import threading
        rows = list(rows or self.rows)
        if not rows:
            messagebox.showinfo(APP_NAME, "Add a video first.")
            return
        self.smart_btn.configure(state="disabled", text="Analysing…")
        for r in rows:
            r.set_status("🔍 Analysing the video…", self.ACCENT)

        def work():
            from .smart import analyse
            res = []
            for r in rows:
                try:
                    res.append((r, analyse(r.path, log=self.log)))
                except Exception as e:      # noqa
                    self.log(f"Smart analyse failed for {os.path.basename(r.path)}: {e}")
                    self.msgs.put(("row", (r, "Waiting", MUTED)))
            self.ui.put(lambda: self._smart_done(res, auto))
        threading.Thread(target=work, daemon=True).start()

    def _smart_done(self, res, auto=False):
        from .smart import for_tab
        from .smart_gui import SmartReport, vram
        self.smart_btn.configure(state="normal", text="🔍 Smart analyse")
        if not res:
            return
        key = self._smart_key()
        for row, a in res:
            o, why = for_tab(key, a, vram(self.app))
            self.smart_row(row, o, a)
            row.set_status("🔍 " + a["summary"], self.ACCENT)
        if auto:          # quietly: each video gets its best settings; controls and windows untouched
            if getattr(self, "_smart_snap", None) is None:
                try:
                    self._smart_snap = self.collect().to_dict()
                except Exception:
                    self._smart_snap = None
            self.log("🔍 Best settings chosen per video - press 🔍 Smart analyse for the report and tips.")
            return
        o, why = for_tab(key, res[0][1], vram(self.app))
        if hasattr(self, "apply_smart"):
            self.apply_smart(o, why, res[0][1])
        try:
            self._smart_snap = self.collect().to_dict()
        except Exception:
            self._smart_snap = None
        applied = None
        if self.app.settings_extra.get("smart_all", True):     # optimise every tab for this video
            from .smart_gui import apply_all
            applied = apply_all(self.app, res[0][1])
            self.log(f"🔍 Best settings for this video set on all {len(applied)} tabs.")
        SmartReport(self.app, res[0][1], key, others=len(res) - 1, applied=applied)

    def smart_row(self, row, o, a):
        row.smart_o = o
        row.smart_a = a
        self.show_recommended_size()

    # ---------------------------------------------------------- 💾 🤖 recommended file size
    def _auto_size_changed(self, on):
        self.app.settings_extra[f"auto_size_{self.KEY}"] = bool(on)

    def recommended_size(self, row, s=None):
        """(GB, reason) for this video with these settings, or (None, '') before it is analysed."""
        a = getattr(row, "smart_a", None)
        if not a:
            return None, ""
        from .smart import out_height, recommend_size
        try:
            s = s or self.collect()
        except Exception:
            s = None
        gb, why = recommend_size(a, out_height(self._smart_key(), s, a) if s is not None else None)
        return min(gb, self.MAX_GB), why

    def show_recommended_size(self):
        """Put the ▼ marker at the first analysed video's recommended size (the slider follows with 🤖 Auto)."""
        ui = getattr(self, "size_ui", None)
        if ui is None:
            return
        for r in self.rows:
            gb, why = self.recommended_size(r)
            if gb is not None:
                ui.set_recommended(gb, why, os.path.basename(r.path))
                return
        ui.set_recommended(None)

    def _cfix_auto(self):
        """🔍 Suggest for this video: measure the first video and pick the colour-correction preset that suits it."""
        if not self.rows:
            messagebox.showinfo(APP_NAME, "Add a video first.")
            return
        path = self.rows[0].path

        def work():
            from .colorfix import suggest
            try:
                p, why = suggest(path, log=self.log)
                self.ui.put(lambda: (self.cfix_var.set(p), self.log(f"🎨 Auto colour correction: {p} - {why}")))
            except Exception as e:      # noqa
                self.log(f"🎨 Could not measure the colours ({e})")
        threading.Thread(target=work, daemon=True).start()

    def smart_vars(self, o, mapping):
        """Show analysed values in the controls: mapping {setting: variable or slider}."""
        for k, v in mapping.items():
            if k in o and v is not None:
                try:
                    v.set(o[k])
                except Exception:
                    pass
        if "color_fix" in o and getattr(self, "cfix_var", None) is not None:
            self.cfix_var.set(o["color_fix"])
        if "target_size_gb" in o and hasattr(self, "size_var") and getattr(self, "auto_size_var", None) is not None \
                and self.auto_size_var.get():
            self.size_var.set(min(max(float(o["target_size_gb"]), MIN_SIZE_GB), self.MAX_GB))

    def next_options(self, settings):
        return [o for o in self.NEXT_OPTIONS if o not in self.chain(settings)]

    # ---------------------------------------------------------- layout
    def _build(self):
        self.grid_columnconfigure(0, weight=5, uniform="c")
        self.grid_columnconfigure(1, weight=6, uniform="c")
        self.grid_rowconfigure(0, weight=1)
        left = ctk.CTkScrollableFrame(self, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        from .gui import WorkflowStrip, number_steps
        from .automatic_settings import add_switch
        self.automatic_settings_var = add_switch(left, self.app, self.KEY)
        app_key = {"colorize": "color"}.get(self.KEY, self.KEY)
        if app_key in ("restore", "color", "upscale", "allinone", "audio"):
            WorkflowStrip(left, self.app, app_key).pack(fill="x", pady=(0, 14))
        c1 = Card(left, self.ADD_TITLE, step=1)
        c1.pack(fill="x", pady=(0, 14))
        b = ctk.CTkFrame(c1.head, fg_color="transparent")
        b.pack(side="right")
        ctk.CTkButton(b, text="＋  Add videos", width=120, height=32, corner_radius=10, fg_color=self.ACCENT,
                      hover_color=self.HOVER, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._add_files).pack(side="left")
        ctk.CTkButton(b, text="Clear", width=60, height=32, corner_radius=10, fg_color=CARD_2,
                      hover_color=BORDER, command=self._clear).pack(side="left", padx=(6, 0))
        self.smart_btn = ctk.CTkButton(b, text="🔍 Smart analyse", width=130, height=32, corner_radius=10,
                                       fg_color=CARD_2, hover_color=self.ACCENT, command=lambda: self.smart())
        self.smart_btn.pack(side="left", padx=(6, 0))
        try:
            from .tutorial import Tooltip
            Tooltip(self.smart_btn, "Looks at each video (real resolution, grain, compression, black & white, "
                                    "animation, shake, frame rate, sound) and sets the best settings of this tab "
                                    "for each one, then shows a report with tips you can try yourself. Runs "
                                    "automatically when you add videos (switch off in the report).")
        except Exception:
            pass
        self.queue_box = ctk.CTkFrame(c1, fg_color="transparent")
        self.queue_box.pack(fill="x", padx=18, pady=(4, 16))
        self.hint = ctk.CTkLabel(self.queue_box, height=90, corner_radius=12, fg_color=CARD_2, text_color=MUTED,
                                 text=self.HINT, font=ctk.CTkFont(size=13))
        self.hint.pack(fill="x")
        self.hint.bind("<Button-1>", lambda e: self._add_files())
        try:
            from tkinterdnd2 import DND_FILES
            self.hint.drop_target_register(DND_FILES)
            self.hint.dnd_bind("<<Drop>>", lambda e: self.add_paths(self.app.tk.splitlist(e.data)))
        except Exception:
            pass
        # 💾 "Save finished videos to" - right under "Add videos"
        from .files_bar import FilesBar
        self.files_bar = FilesBar(left, self.out_dir, self._pick_out, self._open_out,
                                  self.ACCENT, self.HOVER, word="video",
                                  out_placeholder="Leave empty = same folder as the video")
        self.files_bar.pack(fill="x", pady=(0, 14))
        self.build_after_files(left)            # e.g. Colorize: ▶ the automatic process (Start + numbered steps)
        self.build_settings(left)
        number_steps(left, self.ACCENT)         # 1, 2, 3 … in this tab's colour, in on-screen order

        pv = Card(right, self.PREVIEW_TITLE)
        pv.pack(fill="both", expand=True, pady=(0, 14))
        self.pv_mode = ctk.StringVar(value="Side by side")
        self.pv_badge = ctk.CTkLabel(pv.head, text="  BEFORE  ", corner_radius=10, fg_color=CARD_2,
                                     text_color=MUTED, height=24, font=ctk.CTkFont(size=11, weight="bold"))
        self.pv_badge.pack(side="left", padx=10)
        self.pv_caption = ctk.CTkLabel(pv.head, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.pv_caption.pack(side="left")
        self._last_pair = None
        if self.LIVE_PREVIEW:
            self.live_var = ctk.BooleanVar(value=self.app.settings_extra.get("live_preview", True))
            ctk.CTkSwitch(pv.head, text="Live", width=60, variable=self.live_var, progress_color=self.ACCENT,
                          command=self._live_toggle).pack(side="right", padx=(8, 0))
        ctk.CTkSegmentedButton(pv.head, values=["Side by side", "After", "Before"], variable=self.pv_mode,
                               command=lambda v: self._show_preview(), selected_color=self.ACCENT,
                               selected_hover_color=self.HOVER).pack(side="right")
        self.pv_label = ctk.CTkLabel(pv, text="Add a video, pick a moment and press “Preview”",
                                     text_color=MUTED, fg_color="#0a0c10", corner_radius=12)
        self.pv_label.pack(fill="both", expand=True, padx=18, pady=(4, 10))
        self.pv_label.bind("<Configure>", lambda e: self._show_preview())
        self.pv_label.bind("<Double-Button-1>", lambda e: self.open_compare())
        pr = ctk.CTkFrame(pv, fg_color="transparent")
        pr.pack(fill="x", padx=18, pady=(0, 16))
        self.t_var = ctk.DoubleVar(value=0.25)
        tl = ctk.CTkLabel(pr, text="25%", width=50, text_color=MUTED)
        ctk.CTkLabel(pr, text="Moment", text_color=MUTED).pack(side="left", padx=(0, 8))
        ctk.CTkSlider(pr, from_=0, to=1, variable=self.t_var, button_color=self.ACCENT, progress_color=self.ACCENT,
                      command=lambda v: tl.configure(text=f"{v:.0%}")).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(pr, text="⛶", width=40, height=34, fg_color=self.ACCENT, hover_color=self.HOVER,
                      font=ctk.CTkFont(size=16), command=self.open_compare).pack(side="right", padx=(6, 0))
        self.result_btn = ctk.CTkButton(pr, text="✓ Result", width=80, height=34, fg_color=CARD_2,
                                        hover_color=BORDER, command=self.show_result)
        self.result_btn.pack(side="right", padx=(6, 0))
        tl.pack(side="left", padx=8)
        self.pv_btn = ctk.CTkButton(pr, text="👁  Preview", width=110, height=34, fg_color=CARD_2,
                                    hover_color=BORDER, command=self._preview)
        self.pv_btn.pack(side="left")
        if self.LIVE_PREVIEW:
            from .livepreview import LivePreview, fingerprint
            self.live = LivePreview(
                self, lambda: fingerprint(self.collect(), self.rows[0].path, self.t_var.get()) if self.rows else None,
                lambda: self._preview(quiet=True), self.pv_btn, lambda: bool(self.live_var.get()))

        pg = Card(right)
        pg.pack(fill="x")
        hd = ctk.CTkFrame(pg, fg_color="transparent")
        hd.pack(fill="x", padx=18, pady=(16, 6))
        self.stage = ctk.CTkLabel(hd, text="Ready", text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold"))
        self.stage.pack(side="left")
        self.pct = ctk.CTkLabel(hd, text="", text_color=self.ACCENT, font=ctk.CTkFont(size=15, weight="bold"))
        self.pct.pack(side="right")
        self.bar = ctk.CTkProgressBar(pg, height=12, progress_color=self.ACCENT, fg_color=CARD_2)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=18)
        st = ctk.CTkFrame(pg, fg_color="transparent")
        st.pack(fill="x", padx=18, pady=(8, 4))
        self.stats = {}
        for k, t in (("speed", "Average FPS"), ("eta", "Time left"), ("frames", "Frames")):
            bx = ctk.CTkFrame(st, fg_color=CARD_2, corner_radius=10)
            bx.pack(side="left", fill="x", expand=True, padx=(0, 8) if k != "frames" else 0)
            ctk.CTkLabel(bx, text=t, text_color=MUTED, font=ctk.CTkFont(size=11)).pack(pady=(6, 0))
            l = ctk.CTkLabel(bx, text="–", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold"))
            l.pack(pady=(0, 6))
            self.stats[k] = l
        from .ops_panel import OpsPanel
        self.ops = OpsPanel(pg, self.ACCENT)
        self.ops.pack(fill="x", padx=18, pady=(8, 0))
        # (where finished videos are saved: 📤 Output at the top of the tab)
        act = ctk.CTkFrame(pg, fg_color="transparent")
        act.pack(fill="x", padx=18, pady=(10, 8))
        self.start_btn = ctk.CTkButton(act, text=self.START, height=48, corner_radius=12, fg_color=self.ACCENT,
                                       hover_color=self.HOVER, font=ctk.CTkFont(size=16, weight="bold"),
                                       command=self.start_full)
        self.start_btn.pack(side="left", fill="x", expand=True)
        self.test_mode = False
        self.test_btn = ctk.CTkButton(act, text="🧪 Test 30 s", width=110, height=48, corner_radius=12,
                                      fg_color=CARD_2, hover_color=self.ACCENT, command=self.quick_test)
        self.test_btn.pack(side="left", padx=(8, 0))
        self.recipe_btn = ctk.CTkButton(act, text="📋", width=48, height=48, corner_radius=12, fg_color=CARD_2,
                                        hover_color=self.ACCENT, command=self.open_recipes)
        self.recipe_btn.pack(side="left", padx=(8, 0))
        self.build_action_extras(act)
        try:
            from .tutorial import Tooltip
            Tooltip(self.test_btn, "Quick test: processes only 30 seconds from the middle of each video "
                                   "with the current settings. The result is saved with (TEST) in its name, "
                                   "so you can check the look in a minute before running the whole film.")
        except Exception:
            pass
        self.stop_btn = ctk.CTkButton(act, text="■  Stop", width=100, height=48, corner_radius=12, fg_color=CARD_2,
                                      hover_color=BAD, state="disabled", command=self._stop)
        self.stop_btn.pack(side="left", padx=(8, 0))
        rc = ctk.CTkFrame(pg, fg_color="transparent")                # 🩺🔧 check & repair, every tab
        rc.pack(fill="x", padx=18, pady=(0, 6))
        try:
            on = bool(self.app.settings_extra.get("repair_check", {}).get(self.KEY, True))
        except Exception:       # noqa
            on = True
        self.repair_var = ctk.BooleanVar(value=on)
        ctk.CTkSwitch(rc, text="🩺 Check & repair the finished video (before it is saved)", variable=self.repair_var,
                      progress_color=self.ACCENT, command=self._repair_toggle).pack(side="left")
        try:
            from .tutorial import info_icon
            info_icon(rc, ("After the job the finished video is checked every 3 seconds next to the original: "
                           + ("sound that drops out where the original has sound" if self.KEY == "audio" else
                              "black or frozen picture the original doesn't have, broken frames (glitches)"
                              + (", and every frame's colours (flicker, blotches, bleeding, green haze, grey "
                                 "patches)" if self.KEY == "colorize" else ""))
                           + ". Only the places with a problem are made again from the original, checked again, "
                           "and shown before / after - you keep or reject each repair. ⏱ The time it takes is "
                           "estimated before the repairs start, the time left is shown while they run, and the time "
                           "taken is in the log. 🧪 Test clips skip it.")).pack(side="left", padx=4)
        except Exception:       # noqa
            pass
        self.log_box = ctk.CTkTextbox(pg, height=100, fg_color="#0a0c10", text_color="#b6bccd",
                                      font=ctk.CTkFont(family="Consolas", size=12))
        self.log_box.pack(fill="x", padx=18, pady=(0, 16))
        self.log_box.configure(state="disabled")

    def _report(self, path, e, settings=None):
        """📄 An error report for a failed video (error_report.py) -> dict for the ✕ Errors tab."""
        from .errors import friendly
        rep = None
        try:
            from .error_report import write
            rep = write(getattr(self, "DONE_LABEL", self.KEY).replace(" finished!", ""), path, e, settings=settings,
                        log_file=getattr(self.app, "log_file", None))
            self.log(f"📄 Error report saved: {rep}")
        except Exception:       # noqa
            pass
        return dict(name=os.path.basename(path), reason=friendly(e), report=rep, video=path)

    def open_recipes(self):
        """📋 This tab's recipes: save the settings under a name, ▶ start with one, share them."""
        from .recipes_gui import RecipesWindow

        def start(s):
            self._recipe_once = s
            self.start_full()
        return RecipesWindow(self.app, self.KEY, self.collect, start=start,
                             title=getattr(self, "DONE_LABEL", self.KEY).replace(" finished!", ""),
                             video=lambda: self.rows[0].path if self.rows else None)

    def _repair_toggle(self):
        try:
            self.app.settings_extra.setdefault("repair_check", {})[self.KEY] = bool(self.repair_var.get())
            self.app._save_settings()
        except Exception:       # noqa
            pass

    def check_and_repair(self, src, out, s, prog, job_seconds=None):
        """🩺🔧 The finished video checked next to its original; problem places made again (repair_video.py)."""
        if self.test_mode or not bool(getattr(self, "repair_var", None) and self.repair_var.get()):
            return
        from . import repair_video as RV
        from . import ffmpeg_io as fio
        name = os.path.basename(out)
        try:
            dur = float(fio.probe(src).duration or 0)
            speed = (job_seconds / dur) if job_seconds and dur > 0 else None
        except Exception:       # noqa
            speed = None
        nothing = lambda **k: None      # noqa: E731

        def engine(s2):
            return self.engine(s2, self.log, nothing, self.stop_event)
        try:
            if self.KEY == "colorize" and not getattr(self, "_auto_inside", False):
                RV.colour_check(out, log=self.log, progress=prog, stop=self.stop_event,
                                review=lambda items: self.app.review_3d(items, name, kind="colour"),
                                model=getattr(s, "model", "") or "",
                                editor=lambda item: self.app.colour_editor(item, name),
                                auto=self.app.settings_extra.get("colour_repair_mode", "inspect") == "auto")
            RV.repair(src, out, s, self.KEY, engine, log=self.log, progress=prog, stop=self.stop_event,
                      review=lambda items: self.app.review_3d(items, name, kind="video"), speed=speed)
        except InterruptedError:
            self.log("🩺 Check & repair stopped - the video stays as it was made.")
        except Exception as e:      # noqa  (never fails the job)
            self.log(f"🩺 Check & repair skipped ({type(e).__name__}: {str(e)[:160]}) - the video stays as it "
                     "was made.")

    # helpers for subclasses
    def slider_row(self, parent, row, text, tip, var, lo, hi, fmt, steps=20):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=row, column=0, sticky="w", pady=6, padx=(0, 14))
        ctk.CTkLabel(box, text=text, text_color=MUTED, font=ctk.CTkFont(size=13)).pack(side="left")
        info_icon(box, tip).pack(side="left", padx=(4, 0))
        r = ctk.CTkFrame(parent, fg_color="transparent")
        r.grid(row=row, column=1, sticky="ew")
        val = ctk.CTkLabel(r, text=fmt.format(var.get()), width=56, text_color=TEXT)
        sl = ctk.CTkSlider(r, from_=lo, to=hi, number_of_steps=steps, variable=var, button_color=self.ACCENT,
                           progress_color=self.ACCENT, command=lambda v: val.configure(text=fmt.format(v)))
        sl.pack(side="left", fill="x", expand=True)
        val.pack(side="left", padx=(8, 0))
        try:        # keep the number in sync when a value is set by code (One-click fix, recipes …)
            var.trace_add("write", lambda *a: val.configure(text=fmt.format(var.get())))
        except Exception:
            pass
        return sl, val

    def label_row(self, parent, row, text, tip):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=row, column=0, sticky="w", pady=6, padx=(0, 14))
        ctk.CTkLabel(box, text=text, text_color=MUTED, font=ctk.CTkFont(size=13)).pack(side="left")
        if tip:
            info_icon(box, tip).pack(side="left", padx=(4, 0))

    def output_card(self, left, step, chain_options):
        """Output card with file type, size and 'then also …' switches. chain_options: [(key, label)]."""
        s = self.saved
        c = Card(left, "Output", step=step)
        c.pack(fill="x", pady=(0, 14))
        o = ctk.CTkFrame(c, fg_color="transparent")
        o.pack(fill="x", padx=18, pady=(2, 10))
        o.grid_columnconfigure(1, weight=1)
        self.label_row(o, 0, "File type", "MKV keeps every audio track and subtitle. MP4 plays on more devices.")
        self.fmt_var = ctk.StringVar(value=s.get("output_format", "mp4").upper())
        ctk.CTkSegmentedButton(o, values=["MKV", "MP4"], variable=self.fmt_var, selected_color=self.ACCENT,
                               selected_hover_color=self.HOVER).grid(row=0, column=1, sticky="w")
        self.size_var = ctk.DoubleVar(value=min(max(s.get("target_size_gb", self.DEFAULT_GB), MIN_SIZE_GB), self.MAX_GB))
        self.auto_size_var = ctk.BooleanVar(value=bool(self.app.settings_extra.get(f"auto_size_{self.KEY}", True)))
        self.size_ui = None
        if getattr(self, "SHOW_SIZE", True):
            self.label_row(o, 1, "File size", f"{MIN_SIZE_GB:.1f} - {self.MAX_GB:.0f} GB. 🤖 Auto size: every video "
                                              "is saved at its own AI-recommended size (resolution, running time, "
                                              "grain, frame rate, codec) - shown by the ▼ marker. Move the slider "
                                              "to use your own size for every video.")
            from .size_gui import SizeSlider
            self.size_ui = SizeSlider(o, self.size_var, self.auto_size_var, self.ACCENT, MIN_SIZE_GB, self.MAX_GB,
                                      on_auto=self._auto_size_changed).grid(row=1, column=1, sticky="ew")
        else:
            ctk.CTkLabel(o, text="The picture is copied untouched - the file size stays about the same.",
                         text_color=MUTED, font=ctk.CTkFont(size=11)).grid(row=1, column=0, columnspan=2, sticky="w")
        if self.COLOR_FIX:
            from .colorfix import HELP, names
            self.label_row(o, 2, "🎨 Auto colour correction", HELP)
            cf = ctk.CTkFrame(o, fg_color="transparent")
            cf.grid(row=2, column=1, sticky="w")
            v = s.get("color_fix", self.COLOR_FIX_DEFAULT)
            self.cfix_var = ctk.StringVar(value=v if v in names() else self.COLOR_FIX_DEFAULT)
            ctk.CTkOptionMenu(cf, values=names(), variable=self.cfix_var, width=220, fg_color=CARD_2,
                              button_color=self.ACCENT, button_hover_color=self.HOVER).pack(side="left")
            ctk.CTkButton(cf, text="🔍 Suggest for this video", width=170, fg_color=CARD_2, hover_color=self.ACCENT,
                          command=self._cfix_auto).pack(side="left", padx=(8, 0))
        self.chain_vars = {}
        if chain_options:
            box = ctk.CTkFrame(c, fg_color=CARD_2, corner_radius=12)
            box.pack(fill="x", padx=18, pady=(0, 16))
            ctk.CTkLabel(box, text="When finished, automatically also…", text_color=TEXT,
                         font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 2))
            for key, label in chain_options:
                v = ctk.BooleanVar(value=bool(s.get("then_" + ("colorize" if key == "color" else key), False)))
                ctk.CTkSwitch(box, text=label, variable=v, progress_color=ACCENT).pack(anchor="w", padx=12, pady=3)
                self.chain_vars[key] = v
            ctk.CTkLabel(box, text="(uses the settings on those pages) - or answer the prompt when it's done.",
                         text_color=MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(0, 10))

    def save_settings(self):
        try:
            self.app.settings_extra[self.KEY] = self.collect().to_dict()
        except Exception:
            pass
        self.app.settings_extra[self.KEY + "_output_dir"] = self.out_dir.get()

    def log(self, text):
        self.msgs.put(("log", text))
        self.app._log(text)

    # ---------------------------------------------------------- queue
    def add_paths(self, paths):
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
            self.after(150, lambda: self.ask_save_folder(videos))

    def ask_save_folder(self, videos=None):
        """📁 Popup: where should the finished video(s) be saved? Shown once per add, before any processing."""
        if getattr(self, "_asking_save", False) or not self.winfo_exists():
            return
        videos = videos or [r.path for r in self.rows if not row_done(r)] or [r.path for r in self.rows]
        if not videos:
            return
        from . import save_prompt
        from .engines import LETTERS
        self._asking_save = True
        try:
            folder = save_prompt.ask(self, save_prompt.TAB_NAMES.get(self.KEY, self.ADD_TITLE),
                                     self.out_dir.get(), videos,
                                     LETTERS.get(self.STEP, "") if self.STEP else f"({self.SUFFIX})")
        finally:
            self._asking_save = False
        self.out_dir.set(folder)
        self.app.settings_extra[self.KEY + "_output_dir"] = folder
        self._save_confirmed = True
        self.log("📁 Finished videos will be saved to: " + (folder or "the same folder as each original video"))

    def _confirm_save_folder(self):
        if self.rows and not getattr(self, "_save_confirmed", True):
            self.ask_save_folder()

    def _add_paths_now(self, paths):
        existing = {r.path for r in self.rows}
        added = []
        for p in paths:
            p = p.strip("{}")
            if os.path.isdir(p):
                self.add_paths([os.path.join(p, n) for n in sorted(os.listdir(p))])
            elif p.lower().endswith(VIDEO_EXT) and p not in existing:
                r = QueueRow(self.queue_box, p, self._remove,
                             on_scenes=getattr(self, "open_scenes", None), scenes_icon="🎨")
                r.pack(fill="x", pady=3)
                self.rows.append(r)
                existing.add(p)
                added.append(r)
        self.hint.pack_forget() if self.rows else self.hint.pack(fill="x")
        if (added and self.automatic_settings_var.get() and
                self.app.settings_extra.get("smart_auto", True) and hasattr(self, "apply_smart")):
            self.after(300, lambda: self.smart(added, auto=True))

    def _add_files(self):
        ps = filedialog.askopenfilenames(title="Choose videos",
                                         filetypes=[("Videos", " ".join("*" + e for e in VIDEO_EXT)), ("All", "*.*")])
        if ps:
            self.add_paths(list(ps))

    def _remove(self, row):
        if self.worker and self.worker.is_alive():
            return
        row.destroy()
        self.rows.remove(row)
        if not self.rows:
            self.hint.pack(fill="x")
        try:
            self.show_recommended_size()
        except Exception:
            pass

    def _clear(self):
        for r in list(self.rows):
            self._remove(r)

    def _pick_out(self):
        d = filedialog.askdirectory(title="Save finished videos to")
        if d:
            self.out_dir.set(d)

    def _open_out(self):
        d = self.out_dir.get().strip() or FOLDERS["output"]
        os.makedirs(d, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(d)

    def out_path(self, src, fmt):
        base = os.path.splitext(os.path.basename(src))[0]
        folder = self.out_dir.get().strip() or os.path.dirname(src)
        if self.STEP:
            from .engines import step_name
            return os.path.join(folder, f"{step_name(base, self.STEP)}.{fmt}")
        return os.path.join(folder, f"{base} ({self.SUFFIX}).{fmt}")

    # ---------------------------------------------------------- run
    def _busy(self, on):
        self.start_btn.configure(state="disabled" if on else "normal", text="Working…" if on else self.START)
        self.test_btn.configure(state="disabled" if on else "normal")
        if getattr(self, "manual_btn", None) is not None:
            self.manual_btn.configure(state="disabled" if on else "normal")
        self.stop_btn.configure(state="normal" if on else "disabled")
        self.pv_btn.configure(state="disabled" if on else "normal")

    def quick_test(self):
        """Run the normal Start flow, but only on 30 s from the middle of each video."""
        self.test_mode = True
        self._confirm_save_folder()
        self.start()

    def start_full(self):
        self.test_mode = False
        self._confirm_save_folder()
        try:                                             # 🩺 Before you start - only shown when something is wrong
            from .preflight import ask, checks
            paths = [r.path for r in self.rows if not row_done(r)]
            return ask(self.app, checks(paths), self.start)
        except Exception:       # noqa
            self.start()

    def start(self):
        busy = self.app.busy_tool(pause_web=True)        # 🌐 web learning is paused for the job (resumes after)
        if busy:
            messagebox.showinfo(APP_NAME, f"{busy} is running. Please wait or stop it first "
                                          "(all tools use the graphics card).")
            return
        rows = self.pending_rows(ask=True)
        if not rows:
            return
        if self.needs_colour():                       # 🎨 colour models are installed BEFORE the job, never during it
            from .colour_install_gui import ensure
            if not ensure(self.app, self.start):
                return
        s = self.collect()
        rec = getattr(self, "_recipe_once", None)       # 📋 ▶ Start with a recipe: its settings, this once
        if rec is not None:
            self._recipe_once = None
            s = rec
            self.log("📋 Started with the recipe's settings.")
        self._speed_opt_job = bool(self.app.speed_optimized_var.get())
        if not self._space_ok(rows, s):
            return
        from .safety_guard import GUARD                # 🎮 other programs busy on the graphics card?
        from .gpu_free_gui import ask as gpu_window
        if not GUARD.gpu_check(lambda t: messagebox.askyesno(APP_NAME, t), window=lambda u: gpu_window(self.app, u)):
            return
        from .safety_guard import before_job           # 🛩 idle AI photo model out, virtual memory checked
        if not before_job(lambda t: messagebox.askyesno(APP_NAME, t), log=self.log):
            return
        if hasattr(self.app, "free_up_for_job"):       # ⚡ power plan + stay awake (nothing is asked)
            self.app.free_up_for_job()
        # settings for automatic follow-up tools are read now, on the UI thread
        self._chain_settings = {t: self.app.tool_settings(t) for t in self.chain(s)}
        self.save_settings()
        self.app._save_settings()
        self.stop_event.clear()
        self._busy(True)
        self._t_start = time.time()
        self.worker = threading.Thread(target=self._run, args=(rows, s), daemon=True)
        self.worker.start()

    def build_after_files(self, left):
        """Tabs can put something right under “Save finished videos to” (Colorize: the automatic process)."""

    def needs_colour(self):
        """Does this job colorize (e.g. Restore / Upscale with "then colorize")?"""
        try:
            return "color" in self.chain(self.collect())
        except Exception:
            return False

    def pending_rows(self, ask=False):
        """The videos still to be processed. If every video in the list is already finished, ask (when
        ask=True) whether to process them again instead of claiming the list is empty."""
        if not self.rows:
            if ask:
                messagebox.showinfo(APP_NAME, "Add at least one video first.")
            return []
        rows = [r for r in self.rows if not row_done(r)]
        if rows or not ask:
            return rows
        n = len(self.rows)
        if not messagebox.askyesno(APP_NAME, f"{'All ' + str(n) + ' videos' if n > 1 else 'The video'} in the list "
                                             f"{'are' if n > 1 else 'is'} already finished.\n\n"
                                             "Process again with the current settings?"):
            return []
        for r in self.rows:
            r.finished = False
        return list(self.rows)

    def _space_ok(self, rows, s):
        """Warn before starting if a drive is likely to run out of space."""
        try:
            from .diskspace import check
            from .ffmpeg_io import probe
            dur = max(probe(r.path).duration for r in rows)
            steps = 1 + len(self.chain(s)) + (2 if self.KEY == "allinone" else 0)
            msg = check(self.out_dir.get().strip(), dur, getattr(s, "target_size_gb", 4.0) * len(rows),
                        intermediates=steps - 1)
        except Exception:
            return True
        if msg:
            return messagebox.askyesno(APP_NAME, "Low hard-drive space:\n\n" + msg +
                                       "\n\nTip: “Clear temporary files” in Advanced settings frees space "
                                       "from stopped jobs.\n\nStart anyway?")
        return True

    def _stop(self):
        self.stop_event.set()
        self.stage.configure(text="Stopping… (progress is saved)")

    def _run(self, rows, s):
        from .safety_guard import GUARD
        prog = GUARD.wrap(lambda **k: self.msgs.put(("progress", k)), self.stop_event)   # 🛡 pauses when unsafe
        finals = []
        failed = 0
        self._errors = []                                 # ✕ (name, reason, error report) for the pop-up
        base = s
        for n, row in enumerate(rows, 1):
            if self.stop_event.is_set():
                break
            s = self.row_settings(base, row)
            plan = list(self.planned_ops(s))
            for tool in self.chain(s):
                plan += [f"{TOOLS[tool]['name']}: {x}" for x in self.app.tool_ops(tool)]
            self.msgs.put(("movie", (n, len(rows), os.path.basename(row.path), plan)))
            self.msgs.put(("row", (row, "Working…", self.ACCENT)))
            clip = None
            try:
                src = row.path
                out = self.out_path(row.path, s.output_format)
                trim = getattr(row, "trim", None)
                if trim and not self.test_mode:       # ✂ only part of the video
                    from .quicktest import make_trim, trim_out
                    out = trim_out(out)
                    clip = src = make_trim(row.path, trim[0], trim[1], log=self.log)
                    s = _offset(s, max(0.0, float(trim[0] or 0.0)), row.path)   # 🎬 scene times stay right
                if self.test_mode:                    # 🧪 quick test: 30 s from the middle
                    from .quicktest import clear_stale, make_clip, test_out
                    out = test_out(out)
                    clear_stale(out)
                    clip = src = make_clip(row.path, log=self.log)
                    s = _offset(s, None, row.path)
                t_job = time.time()
                engine = self.engine(s, self.log, prog, self.stop_event)
                ret = engine.convert(src, out)
                if isinstance(ret, str) and ret and ret != out and os.path.exists(ret):
                    out = ret                         # e.g. All-in-One: nothing needed -> the original goes on
                    if not self.test_mode and not self.stop_event.is_set():
                        self._learn(row, s, time.time() - t_job, True, out,
                                    components=getattr(engine, "completed_steps", ()))
                elif os.path.exists(out) and not self.stop_event.is_set():
                    job_s = time.time() - t_job
                    if not self.test_mode:                # 🎬 parts with their own recipe
                        try:
                            from . import scene_recipes
                            nothing = lambda **k: None   # noqa: E731
                            scene_recipes.apply(self.KEY, src, out, s,
                                                lambda s2: self.engine(s2, self.log, nothing, self.stop_event),
                                                log=self.log, progress=prog, stop=self.stop_event, video=row.path)
                        except InterruptedError:
                            raise
                        except Exception as e:      # noqa
                            self.log(f"🎬 Per-scene settings skipped ({type(e).__name__}: {e})")
                    self.check_and_repair(src, out, s, prog, job_seconds=job_s)
                    from . import stats                  # 📊
                    stats.record(self.KEY, src, time.time() - t_job, True, s, out)
                    if not self.test_mode:               # 🧠 this tab's learning engine
                        self._learn(row, s, time.time() - t_job, True, out,
                                    components=getattr(engine, "completed_steps", ()))
                done_txt = "🧪 Test done" if self.test_mode else "✓ Done"
                self.msgs.put(("row", (row, f"{done_txt} → {out}", GOOD)))
                row.finished = not self.test_mode
                if not self.test_mode:
                    try:
                        self.after_row_done(row, s, out)
                    except Exception as e:      # noqa - tidying up never fails the job
                        self.log(f"(clean-up skipped: {e})")
                self.msgs.put(("finished", (row, out)))
                for tool in self.chain(s):            # automatic follow-up tools
                    if self.stop_event.is_set():
                        break
                    name = TOOLS[tool]["name"]
                    self.msgs.put(("row", (row, f"Now running {name}…", ACCENT)))
                    import copy
                    chained = copy.deepcopy(self._chain_settings[tool])
                    if self.KEY == "allinone" and not s.automatic_settings:
                        chained.automatic_settings = False
                        from .automatic_settings import manual
                        manual(chained)
                    out = self.app.run_tool(tool, chained, out, self.log,
                                            lambda **k: prog(**(dict(k, stage=f"{name}: " + k["stage"])
                                                                if "stage" in k else k)),
                                            self.stop_event, self.out_dir.get().strip())
                    self.msgs.put(("row", (row, f"✓ {name} done → {out}", GOOD)))
                    self.msgs.put(("finished", (row, out)))
                finals.append(out)
            except Exception as e:
                if type(e).__name__ == "Cancelled":
                    self.msgs.put(("row", (row, "Paused – press Start to resume", MUTED)))
                    break
                self.log(traceback.format_exc())
                from .errors import friendly
                self.log("➜ " + friendly(e))
                self.msgs.put(("row", (row, "✕ " + friendly(e), BAD)))
                failed += 1
                self._errors.append(self._report(row.path, e, s))
                try:
                    from . import stats                  # 📊
                    stats.record(self.KEY, row.path, 0, False, s)
                except Exception:       # noqa
                    pass
                if not self.test_mode:
                    self._learn(row, s, 0, False, "")
            finally:
                if clip:
                    from .quicktest import cleanup
                    cleanup(clip)
        self.msgs.put(("done", (finals, self.next_options(s) if finals else [], failed)))

    def _job_timer(self):
        """⏱ this tab's time-left / FPS estimator and its progress window."""
        if getattr(self, "_timer", None) is None:
            from .job_timer import JobTimer
            name = self.DONE_LABEL.replace(" finished!", "").replace("!", "")
            self._timer = JobTimer(self, name or self.KEY.title(), self.ACCENT)
        return self._timer

    def _learn(self, row, s, seconds, ok, out, components=()):
        """🧠 Teach this tab's learning engine (tab_learn.py) - and back up what was learned."""
        from . import tab_learning_sync
        tab_learning_sync.observe_job(
            self._smart_key(), row.path, s, seconds, ok, out,
            analysis=getattr(row, "smart_a", None), recommended=getattr(row, "smart_o", None),
            app=self.app, log=self.log, components=components)

    def _poll(self):
        try:
            while True:
                kind, d = self.msgs.get_nowait()
                if kind == "log":
                    self.log_box.configure(state="normal")
                    self.log_box.insert("end", time.strftime("%H:%M:%S  ") + str(d).rstrip() + "\n")
                    self.log_box.see("end")
                    self.log_box.configure(state="disabled")
                elif kind == "movie":
                    self.ops.start_movie(*d)
                    self._fps_stage = None
                    self.stats["speed"].configure(text="–")
                    self.stats["frames"].configure(text="–")
                    self.stats["eta"].configure(text="–")
                    self._job_timer().start_movie(self.ops.movie, getattr(self, "_t_start", None))
                elif kind == "progress" and "preview" in d:
                    self._live(*d["preview"], d.get("preview_frame"))
                elif kind == "progress":
                    if d.get("stage", "") != getattr(self, "_fps_stage", None):
                        self._fps_stage = d.get("stage", "")
                        self.stats["speed"].configure(text="–")
                        self.stats["frames"].configure(text="–")
                        self.stats["eta"].configure(text="–")
                    timer = self._job_timer()
                    est = timer.progress(d)       # ⏱ estimated for steps without fps / eta
                    self.ops.update(d.get("stage", ""), d.get("fraction", 0), est["eta"],
                                    activity=d.get("activity", ""), next_stage=d.get("next_stage"))
                    from .job_timer import apply_labels
                    apply_labels(self.stats, est)
                    if timer.win is not None and timer.win.alive():
                        timer.win.update(est, self.ops.total_time.cget("text"))
                    fr = max(0.0, min(1.0, d.get("fraction", 0)))
                    hook = getattr(self, "progress_hook", None)     # ▶ automatic process: its progress box
                    if hook:
                        try:
                            description = d.get("stage", "")
                            if d.get("activity"):
                                description += "\nNow: " + d["activity"]
                            if d.get("next_stage"):
                                description += "\nNext up: " + d["next_stage"]
                            hook(fr, description, d.get("eta"))
                        except Exception:
                            pass
                    self.bar.set(fr)
                    self.stage.configure(text=d.get("stage", ""))
                    self.pct.configure(text=f"{fr:.1%}")
                elif kind == "row":
                    r, t, c = d
                    if r.winfo_exists():
                        r.set_status(t, c)
                elif kind == "finished":
                    r, out = d
                    self._last_pair = (r.path, out)
                    if r.winfo_exists():
                        r.set_finished(out, self.app._save_row_to,
                                       on_3d=lambda row: self.app.send_to("3d", [row.out_path]))
                elif kind == "preview":
                    self.preview_images = d
                    self.pv_btn.configure(state="normal", text="👁  Preview")
                    quiet = getattr(self, "_pv_quiet", False)
                    self._badge("● LIVE PREVIEW" if quiet else "PREVIEW", "#3b82f6",
                                "updated automatically after a setting changed" if quiet
                                else "single frame with the current settings")
                    self._show_preview()
                    if quiet:                         # live updates also show in their own window
                        from .livepreview import open_window
                        open_window(self, self.app, self.ADD_TITLE.replace("Add ", "").capitalize(), auto=True)
                elif kind == "result":
                    self.preview_images = d
                    self._badge("✓ RESULT", GOOD, "finished file vs original - move “Moment” to compare")
                    self._show_preview()
                elif kind == "error":
                    self.pv_btn.configure(state="normal", text="👁  Preview")
                    messagebox.showerror(APP_NAME, d)
                elif kind == "pv_status":         # e.g. "⬇ 45% · 63 / 140 MB" while a model downloads
                    if str(self.pv_btn.cget("state")) == "disabled":
                        self.pv_btn.configure(text=d)
                        self._badge("⬇ DOWNLOADING MODEL", "#f59e0b", "first use only - the preview follows")
                elif kind == "pv_quiet":          # live preview failed: just note it, no popup
                    self.pv_btn.configure(state="normal", text="👁  Preview")
                    self.log("Live preview: " + d.splitlines()[-1])
                elif kind == "done":
                    self._job_timer().finish()
                    self._busy(False)
                    if hasattr(self.app, "restore_freeup"):    # ⚡ your own power plan back
                        self.after(300, self.app.restore_freeup)
                    finals, options, failed = d
                    stopped = self.stop_event.is_set()
                    hook, self.done_hook = getattr(self, "done_hook", None), None
                    if hook:                                # ▶ automatic process: close its box
                        try:
                            hook(stopped)
                        except Exception:
                            pass
                    self.ops.complete(stopped)
                    self.stage.configure(text="Paused" if stopped else "All done 🎉")
                    if finals and not stopped and self._last_pair:
                        self.show_result()
                    if not stopped and (finals or failed) and hook is None:   # ✓ task-complete pop-up
                        TaskCompleteDialog(self.app, self.DONE_LABEL, finals, failed=failed,
                                           elapsed=time.time() - getattr(self, "_t_start", time.time()),
                                           options=options, test=self.test_mode,
                                           errors=list(getattr(self, "_errors", [])),
                                           retry=self.start_full if failed else None)
                    if not stopped and (finals or failed) and hasattr(self.app, "job_finished"):
                        self.after(1500, self.app.job_finished)      # ⏻ sleep / shut down if chosen
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ---------------------------------------------------------- preview
    LIVE_PREVIEW = True      # re-render the preview by itself when a setting changes
    COLOR_FIX = True         # 🎨 auto colour correction menu in the Output card
    COLOR_FIX_DEFAULT = "Off"

    def __init_subclass__(cls, **kw):
        """Every tab's collect() also reports the 🎨 colour-correction preset."""
        super().__init_subclass__(**kw)
        if "collect" in cls.__dict__:
            orig = cls.__dict__["collect"]

            def collect(self, _orig=orig):
                s = _orig(self)
                if hasattr(s, "automatic_settings"):
                    s.automatic_settings = bool(self.automatic_settings_var.get())
                    if not s.automatic_settings:
                        from .automatic_settings import manual
                        manual(s)
                if hasattr(s, "analysis_tab"):
                    s.analysis_tab = self.KEY
                v = getattr(self, "cfix_var", None)
                if v is not None and hasattr(s, "color_fix"):
                    s.color_fix = v.get()
                    if hasattr(s, "auto_correct"):
                        s.auto_correct = v.get() != "Off"
                return s
            cls.collect = collect

    def _live_toggle(self):
        self.app.settings_extra["live_preview"] = bool(self.live_var.get())
        try:
            self.app._save_settings()
        except Exception:
            pass

    def _preview(self, quiet=False):
        if not self.rows:
            if not quiet:
                messagebox.showinfo(APP_NAME, "Add a video first.")
            return
        self._speed_opt_job = bool(self.app.speed_optimized_var.get())
        path, s, frac = self.rows[0].path, self.collect(), float(self.t_var.get())
        try:
            s = self.row_settings(s, self.rows[0])          # the per-video (analysed) settings
        except Exception:
            pass
        if not quiet and getattr(self, "live", None):
            self.live.mark_current()
        self._pv_quiet = quiet
        self.pv_btn.configure(state="disabled", text="Live…" if quiet else "Rendering…")

        def work():
            try:
                import numpy as np
                from .ffmpeg_io import probe
                info = probe(path)
                def plog(m):      # downloads before the first preview show on the Preview button too
                    self.log(m)
                    t = str(m).strip()
                    if "download" in t.lower() or " MB" in t:
                        tail = t.split(":", 1)[-1].strip() if "%" in t else "downloading model"
                        short = "⬇ " + " · ".join(tail.split(" · ")[:2])[:22]
                        self.msgs.put(("pv_status", short))
                before, after = self.engine(s, plog, None, None).preview(path, info.duration * frac)
                if before.shape != after.shape:
                    from PIL import Image as _I
                    before = np.asarray(_I.fromarray(before).resize((after.shape[1], after.shape[0])))
                self.msgs.put(("preview", {"Before": before, "After": after,
                                           "Side by side": np.concatenate([before, after], axis=1)}))
            except Exception as e:
                self.log(traceback.format_exc())
                self.msgs.put(("pv_quiet" if quiet else "error", f"Preview failed:\n{e}"))
        threading.Thread(target=work, daemon=True).start()

    def open_compare(self):
        """Separate window that can go full screen, with side-by-side and split-slider comparison."""
        w = getattr(self, "_compare", None)
        if w is not None and w.winfo_exists():
            w.lift()
            return
        from .livepreview import open_window
        open_window(self, self.app, self.ADD_TITLE.replace("Add ", "").capitalize())

    def app_extra(self):
        return self.app.settings_extra

    def _badge(self, text, color, caption=""):
        self.pv_badge.configure(text=f"  {text}  ", fg_color=color, text_color="white")
        self.pv_caption.configure(text=caption)

    @staticmethod
    def _pair(before, after):
        import numpy as np
        if before.shape[0] != after.shape[0]:   # match heights, keep each image's own aspect ratio
            w = max(1, int(round(before.shape[1] * after.shape[0] / before.shape[0])))
            before = np.asarray(Image.fromarray(before).resize((w, after.shape[0])))
        return {"Before": before, "After": after, "Side by side": np.concatenate([before, after], axis=1)}

    def _live(self, before, after, frame=None):
        """DURING: newest frame from the running job."""
        self.preview_images = self._pair(before, after)
        self._badge("● LIVE", "#ef4444", f"processing frame {frame:,}" if frame is not None else "processing")
        self._show_preview()

    def show_result(self):
        """AFTER: frame from the finished file next to the original at the 'Moment' position."""
        if not self._last_pair:
            return
        src, out = self._last_pair
        frac = float(self.t_var.get())

        def work():
            try:
                from .ffmpeg_io import probe, read_frame_at
                si, oi = probe(src), probe(out)
                b = read_frame_at(si, si.duration * frac)
                a = read_frame_at(oi, oi.duration * frac)
                if b is not None and a is not None:
                    self.msgs.put(("result", self._pair_for_result(b, a)))
            except Exception as e:
                self.log(f"Result preview failed: {e}")
        threading.Thread(target=work, daemon=True).start()

    def _pair_for_result(self, b, a):
        from .live import shrink
        return self._pair(shrink(b), shrink(a, 1280 if a.shape[1] > 2 * b.shape[1] - 4 else 720))

    def _show_preview(self):
        if not self.preview_images:
            return
        img = self.preview_images.get(self.pv_mode.get())
        if img is None:
            return
        pil = Image.fromarray(img)
        bw = max(100, self.pv_label.winfo_width() - 16)
        bh = max(100, self.pv_label.winfo_height() - 16)
        sc = min(bw / pil.width, bh / pil.height)
        size = (max(1, int(pil.width * sc)), max(1, int(pil.height * sc)))
        ci = ctk.CTkImage(light_image=pil, dark_image=pil, size=size)
        self.pv_label.configure(image=ci, text="")
        self.pv_label._img_ref = ci


def _offset(s, start, path=None):
    """Settings that know per-scene times (Colorize) learn where the trimmed / test clip starts in the film."""
    if not hasattr(s, "time_offset"):
        return s
    import copy
    if start is None:                                  # 🧪 quick test: the same middle as make_clip
        try:
            from . import ffmpeg_io as fio
            from .quicktest import TEST_SECONDS
            d = fio.probe(path).duration
            start = max(0.0, d / 2 - min(TEST_SECONDS, max(1.0, d)) / 2)
        except Exception:      # noqa
            start = 0.0
    s = copy.copy(s)
    s.time_offset = float(start)
    if path and hasattr(s, "pins_video") and not s.pins_video:
        s.pins_video = path                            # 📍 the clip uses the pins of the whole film
    return s
