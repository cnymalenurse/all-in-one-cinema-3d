# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📦 Final step window (finisher.py): each finished movie gets its own size (🤖 the recommended size for good
quality is suggested - you choose), every action confirmed by you, optional settings in the ▼ More settings box. Opens by itself after a job; 📦 Final step… in the header for any
movie."""
import os
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT

ACCENT_HOVER = "#6a4cf0"
BAD = "#ef4444"


class FinalStep(ctk.CTkToplevel):
    def __init__(self, app, paths, describe=None, run=None):
        super().__init__(app)
        from . import finisher as FN
        from .uiq import UIQueue
        self.app, self.FN, self.ui = app, FN, UIQueue(self)
        self.o = FN.options(app)
        self._describe = describe or FN.describe
        self._run = run or FN.finish
        self.descs, self.rows, self.stop, self.worker = [], [], threading.Event(), None
        self.size_vars, self.vars = [], []
        self._no_sleep = False
        for p in paths:
            try:
                self.descs.append(self._describe(p))
            except Exception as e:      # noqa
                self._log(f"📦 {os.path.basename(p)} can't be read ({type(e).__name__}) - skipped.")
        self.title("📦 Final step")
        self.geometry("960x860")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
            self.attributes("-topmost", True)
            self.after(900, lambda: self.attributes("-topmost", False))
        except Exception:
            pass
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=18, pady=18)
        ctk.CTkLabel(card, text="📦  Final step - ready to keep", text_color=TEXT,
                     font=ctk.CTkFont(size=21, weight="bold")).pack(anchor="w", padx=22, pady=(18, 2))
        ctk.CTkLabel(card, wraplength=820, justify="left", text_color=MUTED, text=(
            "Choose the size of each movie - ▼ marks the 🤖 recommended size for good quality (smaller = softer "
            "picture). What each movie then needs is listed below it - switch off anything you don't want done. "
            "The original aspect ratio and frame rate are always kept, and so are the sound, subtitles, chapters, HDR "
            "and the 3D flag. The finished movie keeps its name and goes into its own folder next to it.")).pack(
            anchor="w", padx=22)
        pre = ctk.CTkFrame(card, fg_color="transparent")
        pre.pack(fill="x", padx=22, pady=(12, 0))
        ctk.CTkLabel(pre, text="🎯 Made for", text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold")).pack(
            side="left")
        from . import finish_plus as FP
        self.FP = FP
        self.preset = ctk.CTkOptionMenu(pre, values=list(FP.PRESETS), width=330, fg_color=CARD_2,
                                        button_color=BORDER, button_hover_color=ACCENT, command=self._set_preset)
        self.preset.set(self.o.get("preset") if self.o.get("preset") in FP.PRESETS else list(FP.PRESETS)[0])
        self.preset.pack(side="left", padx=10)
        self.preset_tip = ctk.CTkLabel(pre, text="", text_color=MUTED, font=ctk.CTkFont(size=11), wraplength=380,
                                       justify="left")
        self.preset_tip.pack(side="left", padx=4)
        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=22, pady=(8, 4))
        ctk.CTkLabel(top, text="Save as", text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        self.cont = ctk.CTkSegmentedButton(top, values=list(FP.CONTAINERS.values()), selected_color=ACCENT,
                                           selected_hover_color=ACCENT_HOVER, command=self._set_container)
        self.cont.set(FP.CONTAINERS.get(self.o["container"], "MP4"))
        self.cont.pack(side="left", padx=10)
        self.cont_tip = ctk.CTkLabel(top, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.cont_tip.pack(side="left", padx=4)
        self._tips()
        self.more_btn = ctk.CTkButton(card, text="▼  More settings", anchor="w", fg_color=CARD_2, hover_color=BORDER,
                                      height=34, command=self._toggle_more)
        self.more_btn.pack(fill="x", padx=22, pady=(8, 0))
        self.more = ctk.CTkFrame(card, fg_color=CARD_2, corner_radius=10)
        self._build_more()
        self.list = ctk.CTkScrollableFrame(card, fg_color=CARD_2, corner_radius=12)
        self.list.pack(fill="both", expand=True, padx=22, pady=10)
        self.status = ctk.CTkLabel(card, text="", text_color=MUTED, wraplength=820, justify="left")
        self.status.pack(anchor="w", padx=22)
        self.bar = ctk.CTkProgressBar(card, progress_color=ACCENT)
        self.bar.set(0)
        b = ctk.CTkFrame(card, fg_color="transparent")
        b.pack(fill="x", padx=22, pady=(8, 18))
        self.go_btn = ctk.CTkButton(b, text="", height=42, width=300, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                    font=ctk.CTkFont(size=14, weight="bold"), command=self.start)
        self.go_btn.pack(side="right")
        self.skip_btn = ctk.CTkButton(b, text="Skip", width=100, height=42, fg_color=CARD_2, hover_color=BORDER,
                                      command=self._skip)
        self.skip_btn.pack(side="right", padx=8)
        self.add_btn = ctk.CTkButton(b, text="➕ Add movies…", width=140, height=42, fg_color=CARD_2,
                                     hover_color=BORDER, command=self.add_movies)
        self.add_btn.pack(side="right", padx=8)
        self._drop_ready()
        self.ask_var = ctk.BooleanVar(value=bool(self.o.get("ask", True)))
        ctk.CTkCheckBox(b, text="Show this after every job", variable=self.ask_var,
                        command=self._save).pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self._skip)
        self.refresh()

    # ------------------------------------------------------------------ settings
    def _build_more(self):
        FN, f = self.FN, self.more
        f.grid_columnconfigure(1, weight=1)
        r = 0

        def label(t, tip=""):
            nonlocal r
            ctk.CTkLabel(f, text=t, text_color=TEXT).grid(row=r, column=0, sticky="w", padx=14, pady=6)
            if tip:
                ctk.CTkLabel(f, text=tip, text_color=MUTED, font=ctk.CTkFont(size=11)).grid(
                    row=r, column=2, sticky="w", padx=8)
        self.menus = {}
        FP = self.FP
        rows = (
            ("codec", "Video codec", list(FN.CODECS), "Auto = AV1 on graphics cards that make it (RTX 40), else H.265 · "
                                                     "H.264 = oldest players · ProRes/DNxHR = editing · FFV1 = lossless"),
            ("ten_bit", "Colour depth", list(FP.TEN_BIT), "10-bit = smoother skies, no banding (H.265 / AV1 / VP9)"),
            ("size_mode", "Size or quality", list(FP.SIZE_MODES), "Quality level = the size follows the picture"),
            ("quality", "Quality level", list(FP.QUALITY), "used with 'Quality level'"),
            ("accuracy", "Size accuracy", list(FP.ACCURACY), "2-pass = the size you chose almost exactly (CPU)"),
            ("speed", "Speed", list(FN.SPEEDS), "Best = sharpest, slowest"),
            ("resolution", "Resolution", list(FN.RESOLUTIONS), "always the original aspect ratio"),
            ("layout", "🕶 3D layout", list(FP.LAYOUTS), "side-by-side / top-bottom / red-cyan / 2D copy"),
            ("audio", "🔊 Sound format", list(FN.AUDIO), "Keep = every track as it is"),
            ("audio_tracks", "Sound tracks", list(FP.AUDIO_TRACKS), "My language = the code below (eng, deu, fra…)"),
            ("loudness", "Volume", list(FP.LOUDNESS), "level quiet talk and loud bangs · night mode"),
            ("channels", "Channels", list(FP.CHANNELS), "surround → stereo, mixed properly for headphones"),
            ("subs", "💬 Subtitles", list(FP.SUBS), "3D = on both eyes, just in front of the screen"),
            ("hdr", "🌈 HDR", list(FP.HDR), "normal colour = for screens without HDR"),
            ("chapters", "📑 Chapters", list(FP.CHAPTERS), "made at scene changes, about every 5 minutes"),
            ("when_done", "💤 When all are done", list(FP.WHEN_DONE), "for a queue running overnight"))
        for key, title, values, tip in rows:
            label(title, tip)
            m = ctk.CTkOptionMenu(f, values=values, fg_color=CARD, button_color=BORDER, button_hover_color=ACCENT,
                                  command=lambda v, k=key: self._set(k, v), dynamic_resizing=False, width=260)
            m.set(self.o[key] if self.o.get(key) in values else values[0])
            m.grid(row=r, column=1, sticky="w", pady=3)
            self.menus[key] = m
            r += 1
        label("My language", "for sound tracks and subtitles")
        self.lang = ctk.CTkEntry(f, width=80)
        self.lang.insert(0, self.o.get("audio_lang", "eng"))
        self.lang.grid(row=r, column=1, sticky="w", pady=3)
        self.lang.bind("<FocusOut>", lambda e: self._set("audio_lang", self.lang.get().strip() or "eng"))
        r += 1
        self.checks = {}
        for key, text in (("drop_commentary", "Leave out commentary tracks"),
                          ("contact_sheet", "🖼 Make a contact sheet next to each movie"),
                          ("score", "🎯 Measure a quality score against the original")):
            v = ctk.BooleanVar(value=bool(self.o.get(key)))
            ctk.CTkCheckBox(f, text=text, variable=v, command=lambda k=key, v=v: self._set(k, bool(v.get()))).grid(
                row=r, column=0, columnspan=3, sticky="w", padx=14, pady=3)
            self.checks[key] = v
            r += 1

    def _toggle_more(self):
        if self.more.winfo_ismapped():
            self.more.pack_forget()
            self.more_btn.configure(text="▼  More settings")
        else:
            self.more.pack(fill="x", padx=22, pady=(4, 0), after=self.more_btn)
            self.more_btn.configure(text="▲  More settings")

    def _set(self, key, v):
        self.o[key] = v
        if key not in ("preset", "ask", "audio_lang", "contact_sheet", "score", "when_done") and \
                self.o.get("preset") in self.FP.PRESETS and not self.o["preset"].startswith("None"):
            if self.FP.PRESETS[self.o["preset"]].get(key, v) != v:   # you changed something: your own settings now
                self.o["preset"] = list(self.FP.PRESETS)[0]
                self.preset.set(self.o["preset"])
        self._save()
        try:
            self._tips()
        except Exception:       # noqa
            pass
        self.refresh()                     # (the recommended sizes follow codec / resolution)

    def _set_container(self, v):
        self._set("container", {n: k for k, n in self.FP.CONTAINERS.items()}.get(v, "mp4"))

    def _set_preset(self, name):
        """🎯 One click sets the file type, codec, 3D layout, size and sound for the device."""
        self.o = self.FP.apply_preset(self.o, name)
        for k, m in self.menus.items():
            if k in self.o:
                try:
                    m.set(self.o[k])
                except Exception:       # noqa
                    pass
        self.cont.set(self.FP.CONTAINERS.get(self.o["container"], "MP4"))
        self._save()
        self._tips()
        self.refresh()

    def _tips(self):
        FP = self.FP
        tip = FP.PRESET_NOTES.get(self.o.get("preset"), "")
        self.preset_tip.configure(text=tip)
        self.cont_tip.configure(text=FP.CONTAINER_TIPS.get(self.o.get("container"), ""))

    def _save(self):
        self.o["ask"] = bool(self.ask_var.get()) if hasattr(self, "ask_var") else self.o.get("ask", True)
        self.FN.save_options(self.app, self.o)

    # ------------------------------------------------------------------ 📥 the queue
    def add_movies(self, paths=None):
        """➕ More movies into this list (a queue that can run overnight)."""
        if paths is None:
            try:
                from tkinter import filedialog
                paths = filedialog.askopenfilenames(parent=self, title="Movies for the final step", filetypes=[
                    ("Movies", "*.mp4 *.mkv *.mov *.avi *.m2ts *.ts *.webm *.m4v *.wmv"), ("All files", "*.*")])
            except Exception:       # noqa
                paths = ()
        have = {os.path.abspath(d["path"]) for d in self.descs}
        n = 0
        for p in paths or ():
            if not p or os.path.abspath(p) in have or not os.path.isfile(p):
                continue
            try:
                self.descs.append(self._describe(p))
                have.add(os.path.abspath(p))
                n += 1
            except Exception as e:      # noqa
                self._log(f"📦 {os.path.basename(p)} can't be read ({type(e).__name__}) - skipped.")
        if n:
            self.refresh()
        return n

    def _drop_ready(self):
        """Drag movies from Explorer onto this window (when drag-and-drop is installed)."""
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD
            TkinterDnD.DnDWrapper.drop_target_register(self, DND_FILES)

            def dropped(e):
                try:
                    self.add_movies(self.tk.splitlist(e.data))
                except Exception:       # noqa
                    pass
            TkinterDnD.DnDWrapper.dnd_bind(self, "<<Drop>>", dropped)
        except Exception:       # noqa
            pass

    # ------------------------------------------------------------------ 🧪 30-second test
    def test(self, i):
        """30 seconds from the middle with these settings: the size the whole movie will be, a quality score, and
        the piece opens so you can look at it before the real thing."""
        if self.worker is not None and self.worker.is_alive():
            return
        d = self.descs[i]
        keys = {k for k, v in self.vars[i].items() if v.get()}
        size, o = self.target(i), dict(self.o)
        self.status.configure(text=f"🧪 Testing 30 seconds of {os.path.basename(d['path'])}…")
        self.bar.pack(fill="x", padx=22, pady=(4, 0), before=self.status)

        def prog(stage="", fraction=0.0, **k):
            self.ui.put(lambda: (self.bar.set(fraction), self.status.configure(text=f"{stage} ({fraction:.0%})")))

        def work():
            try:
                r = self.FN.test_encode(d["path"], o, keys, size, log=self._log, progress=prog, stop=self.stop)
                msg = (f"🧪 The whole movie would be about {self.FN.gb(r['projected'])}"
                       + (f" · 🎯 quality {r['score']:.0f}/100 - {self.FP.score_words(r['score'])}"
                          if r["score"] is not None else "") + " · the test piece is opening now.")
                self.ui.put(lambda: (self.status.configure(text=msg, text_color=GOOD), self.bar.set(1.0)))
                self._open(r["out"])
            except InterruptedError:
                self.stop.clear()
                self.ui.put(lambda: self.status.configure(text="🧪 Test stopped."))
            except Exception as e:      # noqa
                self.ui.put(lambda e=e: self.status.configure(text=f"🧪 The test failed: {e}", text_color=BAD))
        self.worker = threading.Thread(target=work, daemon=True, name="final-step-test")
        self.worker.start()

    # ------------------------------------------------------------------ the list
    def target(self, i):
        return round(float(self.size_vars[i][0].get()), 1)

    def refresh(self):
        from .size_gui import SizeSlider
        for w in self.rows:
            w.destroy()
        old = list(self.size_vars) or None
        self.rows, self.vars, self.size_vars, self.act_boxes, self.recs = [], [], [], [], []
        for i, d in enumerate(self.descs):
            box = ctk.CTkFrame(self.list, fg_color=CARD, corner_radius=12)
            box.pack(fill="x", padx=6, pady=6)
            ctk.CTkLabel(box, text=f"🎬 {os.path.basename(d['path'])}", text_color=TEXT,
                         font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(10, 0))
            ctk.CTkLabel(box, text=f"now {self.FN.mb(d['size'])} ({self.FN.gb(d['size'])}) · {d['ext'].upper()} · "
                                   f"{d['width']}×{d['height']} · {d['fps_f']:.3f} fps · "
                                   f"{int(d['duration'] // 60)} min", text_color=MUTED,
                         font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14)
            rec, why = self.FN.recommended(d, self.o)
            mine = old[i] if old and i < len(old) else None          # (a movie just added has none yet)
            auto = mine[1].get() if mine else bool(self.o.get("auto_size", True))
            start = rec if auto or not mine else float(mine[0].get())
            sv, av = ctk.DoubleVar(value=start), ctk.BooleanVar(value=auto)
            sl = SizeSlider(box, sv, av, ACCENT, single=True, on_auto=lambda on: self._auto_changed(on))
            sl.pack(fill="x", padx=14, pady=(6, 2))
            sl.set_recommended(rec, why)
            if self.o.get("size_mode") == "Quality level":
                ctk.CTkLabel(box, text=f"🎚 Quality level '{self.o.get('quality', 'High')}' is on (More settings): the "
                                       f"size follows the picture - about {self.FN.quality_estimate(d, self.o):.1f} "
                                       "GB. The size above is not used.", text_color=MUTED, wraplength=760,
                             justify="left", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14)
            try:
                sv.trace_add("write", lambda *a, i=i: self._size_changed(i))
            except Exception:
                pass
            acts = ctk.CTkFrame(box, fg_color="transparent")
            acts.pack(fill="x", pady=(0, 6))
            self.rows.append(box)
            self.size_vars.append((sv, av))
            self.act_boxes.append(acts)
            self.recs.append(rec)
            self.vars.append({})
            self._fill(i)
        self._count()

    def _auto_changed(self, on):
        self.o["auto_size"] = bool(on)
        self._save()

    def _size_changed(self, i):
        n = getattr(self, "_pend", 0) + 1
        self._pend = n
        self.after(250, lambda: self._fill(i) if self._pend == n else None)

    def _fill(self, i):
        """The actions of movie i for its chosen size (each one a switch = your confirmation)."""
        d, box = self.descs[i], self.act_boxes[i]
        for w in box.winfo_children():
            w.destroy()
        keep = {k: v.get() for k, v in self.vars[i].items()}
        vs = {}
        for a in self.FN.actions(d, self.o, self.target(i)):
            row = ctk.CTkFrame(box, fg_color="transparent")
            row.pack(fill="x", padx=14, pady=3)
            v = ctk.BooleanVar(value=keep.get(a["key"], a["on"]) if not a["fixed"] else True)
            sw = ctk.CTkSwitch(row, text=a["title"], variable=v, progress_color=GOOD if a["fixed"] else ACCENT,
                               font=ctk.CTkFont(size=13, weight="bold"))
            sw.pack(anchor="w")
            if a["fixed"]:
                sw.configure(state="disabled")
            ctk.CTkLabel(row, text=a["detail"], text_color="#f59e0b" if "⚠" in a["detail"] else MUTED,
                         wraplength=720, justify="left", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=(46, 0))
            vs[a["key"]] = v
        if not self.FN.needs_work(d, self.o, self.target(i)):
            ctk.CTkLabel(box, text=f"✓ Already {self.FN.gb(d['size'])} - no bigger than the {self.target(i):.1f} GB "
                                   f"you chose, and a {self.o['container'].upper()}: nothing to do (a movie is never "
                                   "made bigger).", text_color=GOOD, wraplength=760, justify="left").pack(
                anchor="w", padx=14, pady=(0, 4))
        else:
            ctk.CTkButton(box, text="🧪 Test 30 seconds", width=170, height=28, fg_color=CARD_2, hover_color=BORDER,
                          command=lambda i=i: self.test(i)).pack(anchor="w", padx=14, pady=(2, 6))
        self.vars[i] = vs
        self._count()

    def _count(self):
        n_work = sum(1 for i, d in enumerate(self.descs[:len(self.size_vars)])     # (cards built so far)
                     if self.FN.needs_work(d, self.o, self.target(i)))
        self.go_btn.configure(text=f"▶  Do the switched-on actions ({n_work} movie{'s' if n_work != 1 else ''})"
                              if n_work else "✓ Close", command=self.start if n_work else self.destroy)

    def chosen(self):
        """[(desc, set of confirmed action keys, size GB)] for the movies that need work."""
        out = []
        for i, (d, vs) in enumerate(zip(self.descs, self.vars)):
            keys = {k for k, v in vs.items() if v.get()} - {"aspect", "fps", "folder"}
            if self.FN.needs_work(d, self.o, self.target(i)) and keys & self.FN.WORK_KEYS:
                out.append((d, keys, self.target(i)))
        return out

    # ------------------------------------------------------------------ doing it
    def start(self):
        jobs = self.chosen()
        if not jobs:
            self.status.configure(text="Nothing is switched on - nothing to do.")
            return
        busy = self.app.busy_tool(pause_web=True) if hasattr(self.app, "busy_tool") else None
        if busy:
            self.status.configure(text=f"{busy} is running - the final step starts when it has finished.")
            return
        self._save()
        self.go_btn.configure(state="disabled")
        self.skip_btn.configure(text="■ Stop", command=self.stop.set)
        self.bar.pack(fill="x", padx=22, pady=(4, 0), before=self.status)
        o = dict(self.o)

        import time as _time
        t0 = _time.time()

        errs = []

        def work():
            done, failed = [], 0
            for i, (d, keys, size) in enumerate(jobs):
                name = os.path.basename(d["path"])

                def prog(stage="", fraction=0.0, **k):
                    f = (i + fraction) / len(jobs)
                    self.ui.put(lambda: (self.bar.set(f), self.status.configure(
                        text=f"{stage} - {name} ({fraction:.0%})  ·  movie {i + 1} of {len(jobs)}")))
                try:
                    done.append(self._run(d["path"], o, keys, size, log=self._log, progress=prog, stop=self.stop))
                except InterruptedError:
                    self._log("📦 Final step stopped - the originals are unchanged.")
                    break
                except Exception as e:      # noqa
                    failed += 1
                    self._log(f"📦 {name}: not changed - {e}")
                    rep = None
                    try:
                        from .error_report import write
                        rep = write("Final step", d["path"], e, settings=None,
                                    log_file=getattr(self.app, "log_file", None), extra=str(o))
                    except Exception:       # noqa
                        pass
                    errs.append(dict(name=name, reason=f"not changed - {e}", report=rep))

            def end():
                try:                                     # ✓ / ✕ the job-complete window (+ 🔔 sound)
                    from .jobpage import TaskCompleteDialog
                    TaskCompleteDialog(self.app, "Final step finished!", done, errors=errs,
                                       elapsed=_time.time() - t0, videos=False,
                                       note=f"{len(done)} movie(s) ready" + (f" → {os.path.dirname(done[0])}"
                                                                             if done else ""))
                except Exception:       # noqa
                    pass
                self.bar.set(1.0)
                from .repair_video import fmt_dur
                txt = (f"✓ {len(done)} movie(s) finished" + (f", {failed} kept as they were (see the log)"
                                                            if failed else "") + f" - ⏱ took {fmt_dur(_time.time() - t0)}.")
                self.status.configure(text=txt, text_color=GOOD if not failed else "#f59e0b")
                self.skip_btn.configure(text="Close", command=self.destroy)
                self.go_btn.configure(state="normal", text="📂 Open folder",
                                      command=lambda: self._open(os.path.dirname(done[0])) if done else None)
                if o.get("when_done") == "Put the PC to sleep" and not self.stop.is_set():
                    self._sleep_countdown(60)
            self.ui.put(end)
        self.worker = threading.Thread(target=work, daemon=True, name="final-step")
        self.worker.start()
        try:
            self.app._final_step = self
        except Exception:
            pass

    def _sleep_countdown(self, n):
        """💤 60 seconds to change your mind, then the PC sleeps."""
        if self._no_sleep:
            return
        if n <= 0:
            self.status.configure(text="💤 Going to sleep…")
            self.FP.sleep_pc()
            return
        self.status.configure(text=f"💤 All done - the PC goes to sleep in {n} s.")
        self.skip_btn.configure(text="✋ Don't sleep", command=self._cancel_sleep)
        self.after(1000, lambda: self._sleep_countdown(n - 1))

    def _cancel_sleep(self):
        self._no_sleep = True
        self.status.configure(text="💤 Sleep cancelled.")
        self.skip_btn.configure(text="Close", command=self.destroy)

    def _skip(self):
        if self.worker is not None and self.worker.is_alive():
            self.stop.set()
            return
        self._save()
        self.destroy()

    def _open(self, folder):
        try:
            os.startfile(folder)        # noqa
        except Exception:       # noqa
            pass

    def _log(self, m):
        try:
            self.app._log(m)
        except Exception:       # noqa
            print(m)


def offer(app, paths):
    """After a job: open the final step when a movie needs something - bigger than its 🤖 recommended size or not
    the chosen file type - and 'Show this after every job' is on."""
    from . import finisher as FN
    o = FN.options(app)
    paths = [p for p in paths if p and os.path.exists(p)]
    if not paths or not o.get("ask", True):
        return None
    need = []
    for p in paths:
        try:
            d = FN.describe(p)
            if FN.needs_work(d, o, FN.recommended(d, o)[0]):
                need.append(p)
        except Exception:       # noqa
            pass
    if not need:
        try:
            app._log(f"📦 Final step: every finished movie already has a good size and is a {o['container'].upper()} ✓")
        except Exception:       # noqa
            pass
        return None
    return FinalStep(app, need)
