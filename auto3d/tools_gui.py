# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Smart Restore page and Upscale & Clean page."""
import os
import threading

import customtkinter as ctk

from .config import MAX_SIZE_GB
from .gui import BORDER, CARD, CARD_2, MUTED, TEXT, Card
from .jobpage import JobPage
from .tutorial import info_icon
from .hdr import PEAKS as HDR_PEAKS


class RestorePage(JobPage):
    KEY = "restore"
    ACCENT = "#10b981"
    HOVER = "#059669"
    ADD_TITLE = "Add old films to restore"
    HINT = "Drop old, dusty or scratched films here\nor click “Add videos”"
    START = "🧹   Restore"
    DONE_LABEL = "Restoration finished!"
    SUFFIX = "Restored"
    STEP = "restore"
    NEXT_OPTIONS = ("upscale", "color", "3d")
    MAX_GB = MAX_SIZE_GB
    DEFAULT_GB = 4.0          # recommended for Restore (see gui.RECOMMENDED_GB)

    def build_settings(self, left):
        from .restore import RestoreSettings, UPSCALE_CHOICES
        s = RestoreSettings.from_dict(self.saved)
        c = Card(left, "Smart Restore", step=2)
        c.pack(fill="x", pady=(0, 14))
        from .recommend import button as rec_button
        self.rec_btn = rec_button(c.head, self, "restore")
        ctk.CTkLabel(c, text="Removes dust, specks, line scratches, flicker, grain and noise. The film is analysed "
                             "first and every strength is chosen automatically.", text_color=MUTED, wraplength=520,
                     justify="left", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18)
        f = ctk.CTkFrame(c, fg_color="transparent")
        f.pack(fill="x", padx=18, pady=(8, 14))
        f.grid_columnconfigure(1, weight=1)
        self.auto_var = ctk.BooleanVar(value=s.auto)
        a = ctk.CTkFrame(f, fg_color="transparent")
        a.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ctk.CTkSwitch(a, text="Automatic (analyse the film and choose everything)", variable=self.auto_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._toggle).pack(side="left")
        info_icon(a, "Recommended. Measures noise, dust, scratches and flicker on 16 sample spots of the film "
                     "and sets the sliders below for you. Turn off to set them yourself.").pack(side="left", padx=4)
        self.vars = {}
        self.manual_widgets = []
        for r, (key, text, tip) in enumerate((
                ("dust", "Dust & specks", "Removes white/black specks that appear for only one frame. "
                                          "Moving details can still be mistaken for damage."),
                ("scratches", "Line scratches", "Finds thin vertical scratches that stay in place across frames "
                                                "and fills them in from the pixels beside them."),
                ("deflicker", "Deflicker", "Evens out brightness pumping between frames (resets at scene cuts)."),
                ("denoise", "AI grain & noise", "Strength of the AI clean-up (Real-ESRGAN). Higher = cleaner "
                                                "but smoother; lower keeps more film grain."),
                ("low_light", "🌙 Low-light fix", "Brightens dark, murky scenes: shadows and mid-tones are lifted "
                                                 "towards a normal brightness while highlights stay as they are; "
                                                 "smooth over time (no pumping). Done before the AI clean-up, so "
                                                 "the grain it reveals is cleaned too. Only dark frames are "
                                                 "changed. Automatic mode switches it on for dark films.")), start=1):
            v = ctk.DoubleVar(value=getattr(s, key))
            sl, _ = self.slider_row(f, r, text, tip, v, 0, 1, "{:.0%}")
            self.vars[key] = v
            self.manual_widgets.append(sl)
        self.ai_var = ctk.BooleanVar(value=s.ai)
        b = ctk.CTkFrame(f, fg_color="transparent")
        b.grid(row=10, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ctk.CTkSwitch(b, text="Use AI clean-up (Real-ESRGAN)", variable=self.ai_var,
                      progress_color=self.ACCENT).pack(side="left")
        info_icon(b, "Tiny, fast AI model that removes noise and restores detail. Turn off for the classic "
                     "dust/scratch/flicker repair only.").pack(side="left", padx=4)
        self.stab_var = ctk.BooleanVar(value=getattr(s, "stabilize", False))
        st = ctk.CTkFrame(f, fg_color="transparent")
        st.grid(row=8, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ctk.CTkSwitch(st, text="Stabilize shaky video (automatic)", variable=self.stab_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        info_icon(st, "Measures camera shake across the film, separates shake from intended pans, and only "
                      "stabilises when needed - strength and smoothing are chosen automatically. Uses FFmpeg "
                      "vid.stab (or 'deshake'). The picture is zoomed in very slightly instead of showing black "
                      "borders; the aspect ratio is kept.").pack(side="left", padx=4)
        self.label_row(f, 6, "Size", "Keep the original size or upscale. The film is scaled to fit the "
                                     "chosen frame (e.g. 4K = 3840x2160) and keeps its original aspect ratio.")
        self.up_var = ctk.StringVar(value=s.upscale if s.upscale in ("Keep original size", "Full HD 1080p",
                                                                     "2K 1440p", "4K 2160p") else "Keep original size")
        ctk.CTkSegmentedButton(f, values=["Keep original size", "Full HD 1080p", "2K 1440p", "4K 2160p"],
                               variable=self.up_var, selected_color=self.ACCENT,
                               selected_hover_color=self.HOVER).grid(row=6, column=1, sticky="w")
        self.faces_var = ctk.DoubleVar(value=getattr(s, "faces", 0.4))
        self.slider_row(f, 9, "😊 Face restoration", 'Finds faces and sharpens them with the free GFPGAN v1.4 AI: eyes, teeth and skin come back clearly in soft or old video. Strength mixes the result with the original so faces stay natural (40-60% recommended). Faces smaller than 40 pixels are left alone. Slower when many faces are on screen.', self.faces_var, 0, 1, "{:.0%}")
        self.stab = ctk.DoubleVar(value=s.stability)
        self.slider_row(f, 7, "Temporal stability", "Keeps still areas steady between frames so restored "
                        "grain doesn't shimmer.", self.stab, 0, 0.9, "{:.0%}")
        # 🚫 logo / watermark
        self.logo_box = list(getattr(s, "logo", []) or [])
        lg = ctk.CTkFrame(f, fg_color="transparent")
        lg.grid(row=11, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ctk.CTkLabel(lg, text="🚫 Logo / watermark", text_color=TEXT,
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        ctk.CTkButton(lg, text="🔍 Find", width=70, height=28, fg_color=CARD_2, hover_color=self.ACCENT,
                      command=self.find_logo).pack(side="left", padx=(8, 0))
        ctk.CTkButton(lg, text="✏ Mark…", width=74, height=28, fg_color=CARD_2, hover_color=self.ACCENT,
                      command=self.mark_logo).pack(side="left", padx=(4, 0))
        ctk.CTkButton(lg, text="✕", width=30, height=28, fg_color=CARD_2, hover_color=BORDER,
                      command=lambda: self._set_logo([])).pack(side="left", padx=(4, 0))
        self.logo_lbl = ctk.CTkLabel(lg, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.logo_lbl.pack(side="left", padx=6)
        info_icon(lg, "Removes a TV-channel logo or watermark that stays in one place. 🔍 Find looks for it "
                      "automatically on the first video (something that never moves while the picture changes, in "
                      "a corner) and shows you what it found; ✏ Mark lets you type the box yourself (x, y, width, "
                      "height in the video's pixels). The box is filled from the picture around it on every frame. "
                      "All videos in the list use the same box.").pack(side="left", padx=2)
        self._set_logo(self.logo_box)
        self.detailed_damage_var = ctk.BooleanVar(value=s.detailed_damage_scan)
        detail = ctk.CTkFrame(f, fg_color="transparent")
        detail.grid(row=12, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ctk.CTkSwitch(detail, text="Detailed damage scan (slower)", variable=self.detailed_damage_var,
                      progress_color=self.ACCENT).pack(side="left")
        info_icon(detail, "Scans every frame before restoration. Maps motion-matched dust candidates "
                          "and persistent vertical lines by scene. Takes extra time and temporary disk space. "
                          "Detection is not perfect and can miss damage or alter real detail.").pack(side="left", padx=4)
        self.guard_var = ctk.DoubleVar(value=getattr(s, "detail_guard", 0.7))
        self.slider_row(f, 13, "🛡 Detail guard", "Compares every restored frame with the original. Where the "
                        "clean-up bent or smeared shapes, or wiped away real fine detail, the original's detail is "
                        "put back. Spots that Restore repaired on purpose (dust, specks, scratches) are left alone, "
                        "and only detail that is also in the next or previous frame comes back - dust, dirt and "
                        "grain only last one frame, so they don't. Only brightness detail is corrected, colours "
                        "are kept. 0% = off, 70% recommended.", self.guard_var, 0, 1, "{:.0%}")
        self.specks_var = ctk.DoubleVar(value=getattr(s, "deep_specks", 0.0))
        self.mf_var = ctk.DoubleVar(value=getattr(s, "multiframe", 1.0))
        self.slider_row(f, 15, "🎞 Multi-frame detail", "Lines up the frames just before and after with this "
                        "one (following the movement) and merges them where they show the same thing. Film grain "
                        "is different in every frame and cancels out; the real picture is the same and stays - "
                        "so the AI gets a cleaner, more detailed picture, and after the AI the film's own fine "
                        "texture is put back in place of the texture the AI invents. Areas that changed keep this "
                        "frame only (no ghosting), and scene cuts are respected. About 40 ms extra per frame. "
                        "100% recommended, 0% = off.", self.mf_var, 0, 1, "{:.0%}")
        self.slider_row(f, 14, "🧹 Deep speck repair", "Also repairs the bigger blobs of dust and dirt that "
                        "Dust & specks leaves alone. Each spot is checked as a whole: it must be small, appear in "
                        "this frame only (not found again a little further on, like a small moving object), and "
                        "have calm surroundings. It is filled from the frames before and after, or painted in "
                        "from the picture around it where those differ. Works with the automatic plan too. "
                        "0% = off, 70-100% for dusty films. Can occasionally remove a one-frame flash or "
                        "spark.", self.specks_var, 0, 1, "{:.0%}")
        self._toggle()
        self.output_card(left, 3, [("color", "Colorize it (black & white films)"),
                                   ("3d", "Convert it to 3D")])

    def _set_logo(self, box):
        self.logo_box = list(box or [])
        try:
            self.logo_lbl.configure(text=(f"box x {box[0]}, y {box[1]}, {box[2]}x{box[3]}" if box else "off"),
                                    text_color="#ef4444" if box else MUTED)
        except Exception:
            pass

    def mark_logo(self):
        from tkinter import messagebox
        cur = ", ".join(str(v) for v in self.logo_box) if self.logo_box else ""
        d = ctk.CTkInputDialog(title="✏ Logo / watermark box",
                               text="x, y, width, height in the video's pixels\n(e.g. 1700, 40, 180, 90 for a "
                                    "top-right logo in a 1920x1080 film)" + (f"\n\nNow: {cur}" if cur else ""))
        v = d.get_input()
        if v is None:
            return
        try:
            box = [int(float(x)) for x in v.replace(";", ",").split(",")]
            if len(box) != 4 or box[2] < 2 or box[3] < 2 or min(box) < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Logo box", "Please type four numbers: x, y, width, height.")
            return
        self._set_logo(box)

    def find_logo(self):
        import threading
        from tkinter import messagebox
        if not self.rows:
            messagebox.showinfo("Logo", "Add the video first - the logo is looked for on it.")
            return
        path = self.rows[0].path
        self.logo_lbl.configure(text="⏳ looking for a logo…", text_color=MUTED)

        def work():
            try:
                from . import ffmpeg_io as fio
                from .logo import find_logo, preview_image
                info = fio.probe(path)
                box = find_logo(path, log=self.log)
                f = fio.read_frame_at(info, info.duration * 0.5)
                img = preview_image(f, box) if f is not None else None
                self.ui.put(lambda: self._logo_found(box, img))
            except Exception as e:      # noqa
                self.ui.put(lambda e=e: (self._set_logo(self.logo_box),
                                         messagebox.showerror("Logo", f"Could not look for a logo: {e}")))
        threading.Thread(target=work, daemon=True).start()

    def _logo_found(self, box, img):
        from tkinter import messagebox
        self._set_logo(self.logo_box)
        if not box:
            messagebox.showinfo("Logo", "No logo or watermark that stays in one place was found.\n\n"
                                        "If there is one, mark it with ✏ Mark….")
            return
        w = ctk.CTkToplevel(self)
        w.title("🚫 Logo found - remove it?")
        w.transient(self.winfo_toplevel())
        if img is not None:
            im = img.copy()
            im.thumbnail((900, 520))
            ci = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
            lb = ctk.CTkLabel(w, text="", image=ci)
            lb.pack(padx=12, pady=12)
            lb._ref = ci
        ctk.CTkLabel(w, text=f"The red box (x {box[0]}, y {box[1]}, {box[2]}x{box[3]}) will be filled from the "
                             "picture around it on every frame.").pack(padx=12)
        bar = ctk.CTkFrame(w, fg_color="transparent")
        bar.pack(pady=12)
        ctk.CTkButton(bar, text="✓ Remove this logo", fg_color=self.ACCENT, hover_color=self.HOVER,
                      command=lambda: (self._set_logo(box), w.destroy())).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="Cancel", fg_color=CARD_2, hover_color=BORDER, command=w.destroy).pack(side="left")

    def _toggle(self):
        on = not self.auto_var.get()
        for w in self.manual_widgets:
            w.configure(state="normal" if on else "disabled")

    def apply_smart(self, o, why, a):
        self.auto_var.set(bool(o.get("auto", True)))
        self.stab_var.set(bool(o.get("stabilize", False)))
        self.faces_var.set(float(o.get("faces", 0.0)))
        self.smart_vars(o, dict(self.vars, ai=self.ai_var, stability=self.stab))
        self._toggle()

    def collect(self):
        from .restore import RestoreSettings
        js = self.app._collect()
        up = self.up_var.get()
        return RestoreSettings(
            auto=bool(self.auto_var.get()), ai=bool(self.ai_var.get()), upscale=up,
            detailed_damage_scan=bool(self.detailed_damage_var.get()),
            stabilize=bool(self.stab_var.get()), faces=round(self.faces_var.get(), 2),
            detail_guard=round(self.guard_var.get(), 2),
            deep_specks=round(self.specks_var.get(), 2),
            multiframe=round(self.mf_var.get(), 2),
            logo=list(getattr(self, "logo_box", []) or []),
            stability=round(self.stab.get(), 2), output_format=self.fmt_var.get().lower(),
            target_size_gb=round(self.size_var.get(), 1),
            then_colorize=bool(self.chain_vars["color"].get()), then_3d=bool(self.chain_vars["3d"].get()),
            device=js.device, encoder=js.encoder, speed=js.speed,
            **{k: round(v.get(), 2) for k, v in self.vars.items()})

    def engine(self, settings, log, progress, stop):
        from .restore import Restorer
        return Restorer(settings, log=log, progress=progress, stop_event=stop)

    def planned_ops(self, s):
        ops = ["Stabilising: analysing motion", "Stabilising: smoothing camera"] if s.stabilize else []
        return ops + (["Analysing film"] if s.auto else []) + (["Scanning detailed damage"] if s.detailed_damage_scan else []) + ["Restoring", "Finishing"]

    def chain(self, s):
        return [t for t, on in (("color", s.then_colorize), ("3d", s.then_3d)) if on]


from .filters import DENOISE, EXTRA_FILTERS  # noqa: E402  (shared with One-click fix / Fix All)

# Free enhancement presets. Each is built only from the open models in this program; the note says
# which kind of Topaz Video model it plays the same role as (Topaz's own models are proprietary and
# can't be included). keys: resolution, model, denoise, sharpen, ff_denoise, flags, faces
ENHANCE_PRESETS = {
    "Custom (my own settings)": None,
    "General enhance": dict(model="general", denoise=0.5, sharpen=0.2, ff="Off", faces=0.0, flags={},
                            note="All-round upscale & clean-up for most videos - same job as Topaz Proteus."),
    "Low quality & faces": dict(model="general", denoise=0.65, sharpen=0.15, ff="Light (hqdn3d)", faces=0.5,
                                flags=dict(deblock=True), note="Old, small or heavily compressed video with "
                                "people - face restoration on. Same job as Topaz Iris."),
    "Denoise only (keep size)": dict(res="Keep original size", model="general", denoise=0.9, sharpen=0.0,
                                     ff="Best quality, slow (nlmeans)", faces=0.0, flags={},
                                     note="Removes noise and grain without changing the size - same job as "
                                          "Topaz Nyx / Nyx XL."),
    "High fidelity detail": dict(model="x4plus", denoise=0.25, sharpen=0.2, ff="Off", faces=0.3, flags={},
                                 note="Maximum true detail with the big Real-ESRGAN x4plus network (slow) - "
                                      "same job as Topaz Rhea / Rhea XL."),
    "Compressed / old video repair": dict(model="general", denoise=0.8, sharpen=0.1,
                                          ff="Strong temporal (atadenoise)", faces=0.3,
                                          flags=dict(deblock=True, deband=True, chroma=True),
                                          note="Blocky web video, old TV and tape - removes blocks, banding "
                                               "and colour noise. Same job as Topaz Artemis."),
    "Clean HD / CG / animation": dict(model="anime", denoise=0.2, sharpen=0.15, ff="Off", faces=0.0, flags={},
                                      note="Already-clean HD, computer graphics and animation - keeps lines "
                                           "crisp. Same job as Topaz Gaia / Gaia 2."),
    "Sharpen soft footage": dict(model="general", denoise=0.3, sharpen=0.5, ff="Off", faces=0.4,
                                 flags=dict(cas=True), note="Out-of-focus or soft video - extra AI detail plus "
                                 "contrast-adaptive sharpening. Same job as Topaz Theia."),
    "Motion blur reduction (light)": dict(model="x4plus", denoise=0.3, sharpen=0.6, ff="Off", faces=0.3,
                                          flags=dict(cas=True), note="Reduces mild motion blur with strong "
                                          "detail + sharpening. Topaz Themis uses a dedicated deblur model; no "
                                          "comparable free one exists, so this is an approximation."),
    "🛡 Titan (maximum quality)": dict(model="x4plus", denoise=0.4, sharpen=0.15, ff="Light (hqdn3d)",
                                      faces=0.5, flags=dict(deint=True), titan=True,
                                      note="This program's flagship: One-click fix analysis per video, the "
                                           "big x4plus network, face restoration, RIFE motion and Quality "
                                           "speed. Slowest, best."),
}


class UpscalePage(JobPage):
    KEY = "upscale"
    ACCENT = "#06b6d4"
    HOVER = "#0891b2"
    ADD_TITLE = "Add videos to upscale & clean"
    HINT = "Drop videos here\nor click “Add videos”"
    START = "⬆   Upscale & Clean"
    DONE_LABEL = "Upscaling finished!"
    SUFFIX = "Upscaled"
    STEP = "upscale"
    NEXT_OPTIONS = ("color", "3d")
    MAX_GB = MAX_SIZE_GB
    DEFAULT_GB = 5.0

    def build_settings(self, left):
        from .restore import AI_MODELS
        s = self.saved
        fx = ctk.CTkFrame(left, fg_color=CARD_2, corner_radius=16, border_width=2, border_color=self.ACCENT)
        fx.pack(fill="x", pady=(0, 14))
        top = ctk.CTkFrame(fx, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(12, 4))
        self.fix_btn = ctk.CTkButton(top, text="✨  One-click fix", height=40, width=190, corner_radius=12,
                                     fg_color=self.ACCENT, hover_color=self.HOVER,
                                     font=ctk.CTkFont(size=15, weight="bold"), command=self._one_click)
        self.fix_btn.pack(side="left")
        info_icon(top, "Looks at each video and sets everything for it: output size from the REAL detail "
                       "(blown-up DVDs are detected), live action or animation model, denoise and sharpening "
                       "from the grain level, deinterlace, deblock, deband, dot-crawl, auto levels, film grain "
                       "and the frame rate. Each video gets its own settings; you can still change anything "
                       "afterwards.").pack(side="left", padx=8)
        self.fix_lbl = ctk.CTkLabel(fx, text="Add videos, then press One-click fix - every setting below is "
                                             "chosen for each video automatically.", text_color=MUTED,
                                    wraplength=500, justify="left", font=ctk.CTkFont(size=12))
        self.fix_lbl.pack(anchor="w", padx=16, pady=(0, 12))
        c = Card(left, "Size & AI upscaler", step=2)
        from .recommend import button as rec_button
        self.rec_btn = rec_button(c.head, self, "upscale")
        c.pack(fill="x", pady=(0, 14))
        pr = ctk.CTkFrame(c, fg_color="transparent")
        pr.pack(fill="x", padx=18, pady=(2, 0))
        ctk.CTkLabel(pr, text="Enhancement preset", text_color=MUTED, font=ctk.CTkFont(size=13)).pack(side="left")
        self.preset_var = ctk.StringVar(value=s.get("enh_preset", "Custom (my own settings)")
                                        if s.get("enh_preset") in ENHANCE_PRESETS else "Custom (my own settings)")
        ctk.CTkOptionMenu(pr, values=list(ENHANCE_PRESETS), variable=self.preset_var, width=300, fg_color=CARD_2,
                          button_color=BORDER, button_hover_color=self.ACCENT, dynamic_resizing=False,
                          command=self._apply_preset).pack(side="left", padx=10)
        self.preset_note = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=520, justify="left",
                                        font=ctk.CTkFont(size=11))
        self.preset_note.pack(anchor="w", padx=18)
        f = ctk.CTkFrame(c, fg_color="transparent")
        f.pack(fill="x", padx=18, pady=(4, 14))
        f.grid_columnconfigure(1, weight=1)
        self.label_row(f, 0, "Resolution", "The video is scaled to FIT this frame size and always keeps its "
                                           "original aspect ratio - nothing is stretched or cropped. "
                                           "720p = 1280x720, 1080p = 1920x1080, 2K = 2560x1440, 4K = 3840x2160.")
        res = ["Keep original size", "HD 720p", "Full HD 1080p", "2K 1440p", "4K 2160p"]
        self.res_var = ctk.StringVar(value=s.get("upscale", "Full HD 1080p") if s.get("upscale") in res
                                     else "Full HD 1080p")
        ctk.CTkOptionMenu(f, values=res, variable=self.res_var, width=220, fg_color=CARD_2, button_color=BORDER,
                          button_hover_color=self.ACCENT, command=lambda v: self._warn()).grid(row=0, column=1, sticky="w")
        self.label_row(f, 1, "Upscaler", "Real-ESRGAN General: live-action film and TV. Real-ESRGAN AnimeVideo: "
                                         "cartoons and anime. Classic FFmpeg: Lanczos scaling + filters only "
                                         "(fastest, no AI).")
        inv = {v: k for k, v in AI_MODELS.items()}
        self.model_var = ctk.StringVar(value=inv.get(s.get("model", "general"), list(AI_MODELS)[0]))
        ctk.CTkOptionMenu(f, values=list(AI_MODELS), variable=self.model_var, width=330, fg_color=CARD_2,
                          button_color=BORDER, button_hover_color=self.ACCENT).grid(row=1, column=1, sticky="w")
        from .hdr import PEAKS
        self.label_row(f, 4, "HDR output", "SDR → HDR10 for HDR TVs/projectors: normal brightness stays "
                                           "natural (paper white 203 nits) and only highlights - sky, lamps, "
                                           "reflections - are expanded. Plays as HDR10 on HDR screens; leave Off "
                                           "for normal TVs.")
        hdr_vals = ["Off"] + list(PEAKS)
        self.hdr_var = ctk.StringVar(value=s.get("hdr_choice", "Off") if s.get("hdr_choice") in hdr_vals else "Off")
        ctk.CTkOptionMenu(f, values=hdr_vals, variable=self.hdr_var, width=300, fg_color=CARD_2,
                          button_color=BORDER, button_hover_color=self.ACCENT).grid(row=4, column=1, sticky="w")
        self.turbo_var = ctk.BooleanVar(value=bool(s.get("turbo", False)))
        tb = ctk.CTkFrame(f, fg_color="transparent")
        tb.grid(row=6, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ctk.CTkSwitch(tb, text="⚡ Turbo upscale (smaller intermediate)", variable=self.turbo_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        info_icon(tb, "The compact AI works closer to final size instead of a larger intermediate. "
                      "This can save time at the expense of fine detail. Speed and preferred appearance "
                      "depend on the video and hardware; compare a short preview.").pack(side="left", padx=4)
        self.dn = ctk.DoubleVar(value=s.get("denoise", 0.5))
        self.slider_row(f, 2, "AI denoise", "Blend between Real-ESRGAN's strong- and weak-denoise models. "
                        "Lower keeps more natural grain.", self.dn, 0, 1, "{:.0%}")
        self.ufaces = ctk.DoubleVar(value=s.get("faces", 0.4))
        self.slider_row(f, 5, "😊 Face restoration", 'Finds faces and sharpens them with the free GFPGAN v1.4 AI: eyes, teeth and skin come back clearly in soft or old video. Strength mixes the result with the original so faces stay natural (40-60% recommended). Faces smaller than 40 pixels are left alone. Slower when many faces are on screen.', self.ufaces, 0, 1, "{:.0%}")
        self.sharp = ctk.DoubleVar(value=s.get("sharpen", 0.2))
        self.slider_row(f, 3, "Sharpen", "Extra unsharp-mask sharpening after scaling.", self.sharp, 0, 1, "{:.0%}")
        self.umf = ctk.DoubleVar(value=s.get("multiframe", 1.0))
        self.slider_row(f, 7, "🎞 Multi-frame detail", "Lines up the frames just before and after with this one "
                        "and merges them where they show the same thing: grain cancels out, real detail stays, "
                        "and the film's own fine texture replaces the texture the AI would invent. No ghosting on "
                        "movement; scene cuts are respected. About 40 ms extra per frame. 100% recommended.",
                        self.umf, 0, 1, "{:.0%}")

        from .framerate import FPS_CHOICES, METHODS
        fr = Card(left, "Frame rate (smoother motion)", step=3)
        getattr(self.app, "advanced", lambda *w: None)(fr)        # 🧑 Beginner: hidden
        fr.pack(fill="x", pady=(0, 14))
        h = ctk.CTkFrame(fr, fg_color="transparent")
        h.pack(fill="x", padx=18, pady=(4, 14))
        h.grid_columnconfigure(1, weight=1)
        self.label_row(h, 0, "Frame rate", "Keep original = exactly the source's frame rate (recommended; every "
                                           "other tool always keeps it). Or choose a new rate - the running time "
                                           "and audio sync stay the same.")
        fps_row = ctk.CTkFrame(h, fg_color="transparent")
        fps_row.grid(row=0, column=1, sticky="ew")
        self.fps_var = ctk.StringVar(value=s.get("fps_choice", list(FPS_CHOICES)[0]))
        ctk.CTkOptionMenu(fps_row, values=list(FPS_CHOICES) + ["Custom…"], variable=self.fps_var, width=230,
                          fg_color=CARD_2, button_color=BORDER, button_hover_color=self.ACCENT,
                          command=lambda v: self._fps_ui()).pack(side="left")
        self.fps_custom = ctk.CTkEntry(fps_row, width=90, placeholder_text="e.g. 72", fg_color=CARD_2,
                                       border_color=BORDER)
        if s.get("fps_custom"):
            self.fps_custom.insert(0, s["fps_custom"])
        self.fps_note = ctk.CTkLabel(fps_row, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.fps_note.pack(side="left", padx=8)
        self.label_row(h, 1, "Method", "Smooth motion: FFmpeg minterpolate creates real in-between frames (best "
                                       "for raising the rate, slow). Blend: FFmpeg framerate mixes neighbouring "
                                       "frames. Drop/duplicate: FFmpeg fps filter, fastest, best for lowering.")
        inv = {v: k for k, v in METHODS.items()}
        self.fps_method = ctk.StringVar(value=inv.get(s.get("fps_method", "rife"), list(METHODS)[0]))
        self.fps_method_menu = ctk.CTkOptionMenu(h, values=list(METHODS), variable=self.fps_method, width=300,
                                                 fg_color=CARD_2, button_color=BORDER, button_hover_color=self.ACCENT)
        self.fps_method_menu.grid(row=1, column=1, sticky="w")
        self._fps_ui()

        cl = Card(left, "Clean up the picture (FFmpeg filters)", step=4)
        getattr(self.app, "advanced", lambda *w: None)(cl)        # 🧑 Beginner: hidden
        cl.pack(fill="x", pady=(0, 14))
        g = ctk.CTkFrame(cl, fg_color="transparent")
        g.pack(fill="x", padx=18, pady=(4, 14))
        g.grid_columnconfigure(1, weight=1)
        self.label_row(g, 0, "Denoise", "Classic FFmpeg noise filters applied before upscaling.")
        self.den_var = ctk.StringVar(value=s.get("ff_denoise", "Off"))
        ctk.CTkOptionMenu(g, values=list(DENOISE), variable=self.den_var, width=260, fg_color=CARD_2,
                          button_color=BORDER, button_hover_color=self.ACCENT).grid(row=0, column=1, sticky="w")
        self.flags = {}
        for r, (key, text, tip, default) in enumerate((
                ("deint", "Deinterlace (auto)", "Removes interlacing comb lines (bwdif). Only frames that are "
                                                "interlaced are touched.", True),
                ("deblock", "Remove blocky compression", "Smooths 8x8 compression blocks from old DVDs/web videos.",
                 False),
                ("deband", "Remove colour banding", "Smooths stair-steps in skies and gradients.", False),
                *[(k, v[0], v[2], v[3]) for k, v in EXTRA_FILTERS.items()]), start=1):
            v = ctk.BooleanVar(value=s.get("ff_" + key, default))
            row = ctk.CTkFrame(g, fg_color="transparent")
            row.grid(row=r, column=0, columnspan=2, sticky="w", pady=3)
            ctk.CTkSwitch(row, text=text, variable=v, progress_color=self.ACCENT).pack(side="left")
            info_icon(row, tip).pack(side="left", padx=4)
            self.flags[key] = v
        self.warn = ctk.CTkLabel(left, text="", text_color="#f59e0b", wraplength=520, justify="left",
                                 font=ctk.CTkFont(size=12))
        self.warn.pack(anchor="w", padx=6)
        # logical order for the user: clean the picture -> enlarge it -> smoother motion -> save
        for card in (cl, c, fr):
            card.pack_forget()
        for card in (cl, c, fr):
            card.pack(fill="x", pady=(0, 14), before=self.warn)
        self.output_card(left, 5, [("color", "Colorize it (black & white videos)"), ("3d", "Convert it to 3D")])
        self._warn()

    def _fps_ui(self):
        custom = self.fps_var.get() == "Custom…"
        if custom:
            self.fps_custom.pack(side="left", padx=(6, 0), before=self.fps_note)
        else:
            self.fps_custom.pack_forget()
        keep = self.fps_var.get().startswith("Keep")
        self.fps_method_menu.configure(state="disabled" if keep else "normal")
        self.fps_note.configure(text="output = source frame rate" if keep else "")

    def _target_fps(self):
        from .framerate import FPS_CHOICES, parse_fps
        v = self.fps_var.get()
        if v == "Custom…":
            f = parse_fps(self.fps_custom.get())
            if f is None:
                self.fps_note.configure(text="⚠ enter 1-240", text_color="#ef4444")
                return ""
            return f"{f.numerator}/{f.denominator}"
        return FPS_CHOICES.get(v, "")

    # ---- per-video size / frame rate (popup)
    def add_paths(self, paths):
        before = {r.path for r in self.rows}
        super().add_paths(paths)
        new = [r.path for r in self.rows if r.path not in before]
        for r in self.rows:
            if r.path in new:
                self._add_gear(r)
        if new:
            self.after(100, lambda: self._ask(new))

    def _add_gear(self, row):
        if getattr(row, "_gear", None):
            return
        row._gear = ctk.CTkButton(row, text="⚙", width=30, height=28, fg_color="transparent",
                                  hover_color=BORDER, text_color=MUTED, command=lambda r=row: self._ask([r.path]))
        row._gear.pack(side="right", padx=(0, 2), before=row.remove_btn)

    def _ask(self, paths):
        from .upscale_dialog import UpscaleDialog
        try:
            UpscaleDialog(self.app, paths, dict(upscale=self.res_var.get(), fps_choice=self.fps_var.get(),
                                                 fps_method=self.collect().fps_method), self._apply_choice)
        except Exception as e:
            self.log(f"Could not read the video for the upscale popup: {e}")

    def _apply_choice(self, paths, choice):
        for r in self.rows:
            if r.path in paths:
                prev = getattr(r, "up_override", None) or {}
                r.up_override = dict(prev, **choice)       # keep Smart/One-click picks, popup sets size/fps
                r.dialog_choice = True
                r.set_status(f"Upscale {choice['label']}", self.ACCENT)

    def row_settings(self, s, row):
        import copy
        o = getattr(row, "up_override", None)
        if not o:
            return self.apply_size(copy.copy(s), row)      # 💾 🤖 this video's recommended size
        s2 = copy.copy(s)
        s2.upscale, s2.target_fps, s2.fps_method = o["upscale"], o["target_fps"], o["fps_method"]
        for k in ("model", "denoise", "sharpen", "ff_pre", "faces", "multiframe"):      # set by ✨ One-click fix
            if k in o:
                setattr(s2, k, o[k])
        if "model" in o:
            s2.ai = o["model"] != "classic"
        return self.apply_size(s2, row)                    # 💾 sized for THIS video's new resolution

    def recommended_size(self, row, s=None):
        o = getattr(row, "up_override", None)
        if s is None and o:
            import copy
            try:
                s = copy.copy(self.collect())
                s.upscale = o["upscale"]
            except Exception:
                s = None
        return super().recommended_size(row, s)

    def apply_smart(self, o, why, a):
        r = dict(a["upscale"])
        r["faces"] = o.get("faces", 0.0)
        self._apply_fix([], show_only=r)
        self.smart_vars(o, {})

    def smart_row(self, row, o, a):
        r = dict(a["upscale"])
        r["faces"] = o.get("faces", 0.0)
        keep = getattr(row, "up_override", None) if getattr(row, "dialog_choice", False) else None
        self._apply_fix([(row, r)], quiet=True)
        if keep:                                  # the user's own size / frame-rate choice wins
            for k in ("upscale", "target_fps", "fps_method", "label"):
                row.up_override[k] = keep[k]
        row.smart_a = a
        self.show_recommended_size()

    def _apply_preset(self, name):
        from .restore import AI_MODELS
        p = ENHANCE_PRESETS.get(name)
        if not p:
            self.preset_note.configure(text="")
            return
        inv = {v: k for k, v in AI_MODELS.items()}
        if p.get("res"):
            self.res_var.set(p["res"])
        self.model_var.set(inv.get(p["model"], self.model_var.get()))
        self.dn.set(p["denoise"])
        self.sharp.set(p["sharpen"])
        self.ufaces.set(p["faces"])
        self.den_var.set(p["ff"])
        for k, v in self.flags.items():
            if k != "deint":
                v.set(bool(p["flags"].get(k, False)))
        if p["flags"].get("deint"):
            self.flags["deint"].set(True)
        if p.get("titan"):
            self.fps_method.set(next(k for k, v in __import__("auto3d.framerate", fromlist=["METHODS"]).METHODS.items()
                                     if v == "rife"))
            self.app.speed_var.set("Quality")
            if self.rows:
                self._one_click(keep_model=True)
        self.preset_note.configure(text="ⓘ " + p["note"])
        self._warn()

    # ---------------------------------------------------------- ✨ one-click fix
    def _ff_from(self, flags, den_name):
        from .ffmpeg_io import has_filter
        parts, tail = [], []
        if flags.get("deint") and has_filter("bwdif"):
            parts.append("bwdif=mode=send_frame:deint=interlaced")
        if flags.get("deblock") and has_filter("deblock"):
            parts.append("deblock")
        d = DENOISE.get(den_name, "")
        if d and has_filter(d.split("=")[0]):
            parts.append(d)
        if flags.get("deband") and has_filter("deband"):
            parts.append("deband")
        for key, (_, flt, _, _) in EXTRA_FILTERS.items():
            if flags.get(key) and has_filter(flt.split("=")[0]):
                (tail if key == "grain" else parts).append(flt)
        return ",".join(parts + tail)

    def _one_click(self, keep_model=False):
        import threading
        from tkinter import messagebox
        if not self.rows:
            messagebox.showinfo("One-click fix", "Add a video first.")
            return
        self.fix_btn.configure(state="disabled", text="Analysing…")
        self.fix_lbl.configure(text="Looking at resolution, grain, compression, contrast and motion…")
        rows = list(self.rows)

        def work():
            from .upscale_auto import recommend
            res = []
            for r in rows:
                try:
                    res.append((r, recommend(r.path, log=self.log)))
                except Exception as e:      # noqa
                    self.log(f"One-click fix could not analyse {r.path}: {e}")
            self.ui.put(lambda: self._apply_fix(res, keep_model))
        threading.Thread(target=work, daemon=True).start()

    def _apply_fix(self, res, keep_model=False, show_only=None, quiet=False):
        from .framerate import METHODS as FPS_METHODS
        from .restore import AI_MODELS
        self.fix_btn.configure(state="normal", text="✨  One-click fix")
        if not res and show_only is None:
            self.fix_lbl.configure(text="Could not analyse the videos - see the log.")
            return
        inv_m = {v: k for k, v in AI_MODELS.items()}
        inv_f = {v: k for k, v in FPS_METHODS.items()}
        if keep_model:                        # Titan: analysis per video, but the best model + faces
            for _, r in res:
                if r["model"] != "anime":
                    r["model"] = "x4plus"
                r["faces"] = 0.5
                r["fps_method"] = "rife"
        for row, r in res:
            row.up_override = dict(upscale=r["upscale"], target_fps=r["target_fps"], fps_method=r["fps_method"],
                                   label=r["label"], model=r["model"], denoise=r["denoise"], sharpen=r["sharpen"],
                                   ff_pre=self._ff_from(r["flags"], r["ff_denoise"]), faces=r.get("faces", 0.0),
                                   multiframe=r.get("multiframe", 1.0))
            row.set_status(r["label"], self.ACCENT)
        if quiet:
            return
        r = show_only if show_only is not None else res[0][1]   # show the first video's choices
        self.res_var.set(r["upscale"])
        self.model_var.set(inv_m.get(r["model"], self.model_var.get()))
        self.dn.set(r["denoise"])
        self.sharp.set(r["sharpen"])
        self.ufaces.set(float(r.get("faces", 0.0)))
        self.umf.set(float(r.get("multiframe", 1.0)))
        self.den_var.set(r["ff_denoise"])
        for k, v in r["flags"].items():
            if k in self.flags:
                self.flags[k].set(bool(v))
        self.fps_var.set(r["fps_choice"])
        self.fps_method.set(inv_f.get(r["fps_method"], self.fps_method.get()))
        self._fps_ui()
        self._warn()
        txt = "✓ " + " ".join(r["reasons"])
        if len(res) > 1:
            txt += f"   ({len(res)} videos - each got its own settings, shown on its row.)"
        if show_only is not None:
            txt = "🔍 Smart analyse: " + txt
        self.fix_lbl.configure(text=txt)

    def _warn(self):
        r = self.res_var.get()
        if "2160" in r or "1440" in r:
            self.warn.configure(text="Tip: for 2K/4K keep 🤖 Auto size on (or choose 8-15 GB) - a full-length film needs the "
                                     "extra bitrate to keep the new detail. 4K AI upscaling is also much slower "
                                     "than 1080p.")
        else:
            self.warn.configure(text="")

    def _ff_chain(self):
        from .ffmpeg_io import has_filter
        parts = []
        if self.flags["deint"].get() and has_filter("bwdif"):
            parts.append("bwdif=mode=send_frame:deint=interlaced")
        if self.flags["deblock"].get() and has_filter("deblock"):
            parts.append("deblock")
        d = DENOISE.get(self.den_var.get(), "")
        if d and has_filter(d.split("=")[0]):
            parts.append(d)
        if self.flags["deband"].get() and has_filter("deband"):
            parts.append("deband")
        tail = []
        for key, (_, flt, _, _) in EXTRA_FILTERS.items():
            if key in self.flags and self.flags[key].get() and has_filter(flt.split("=")[0]):
                (tail if key == "grain" else parts).append(flt)
        return ",".join(parts + tail)

    def collect(self):
        from .framerate import METHODS as FPS_METHODS
        from .restore import AI_MODELS, RestoreSettings
        js = self.app._collect()
        model = AI_MODELS.get(self.model_var.get(), "general")
        s = RestoreSettings(auto=False, deflicker=0, dust=0, scratches=0, denoise=round(self.dn.get(), 2),
                            ai=model != "classic", model=model, upscale=self.res_var.get(),
                            sharpen=round(self.sharp.get(), 2), stability=0.3, ff_pre=self._ff_chain(),
                            target_fps=self._target_fps(),
                            fps_method=FPS_METHODS.get(self.fps_method.get(), "interpolate"),
                            output_format=self.fmt_var.get().lower(), target_size_gb=round(self.size_var.get(), 1),
                            then_colorize=bool(self.chain_vars["color"].get()),
                            then_3d=bool(self.chain_vars["3d"].get()), device=js.device, encoder=js.encoder,
                            speed=js.speed)
        from .hdr import PEAKS
        s.hdr = PEAKS.get(self.hdr_var.get(), 0)
        s.faces = round(self.ufaces.get(), 2)
        s.multiframe = round(self.umf.get(), 2)
        s.turbo = bool(self.turbo_var.get()) if hasattr(self, "turbo_var") else False
        return s

    def save_settings(self):
        super().save_settings()
        d = self.app.settings_extra.get(self.KEY, {})
        d.update(enh_preset=self.preset_var.get(), hdr_choice=self.hdr_var.get(), faces=round(self.ufaces.get(), 2), multiframe=round(self.umf.get(), 2), ff_denoise=self.den_var.get(), fps_choice=self.fps_var.get(), fps_custom=self.fps_custom.get(),
                 **{"ff_" + k: bool(v.get()) for k, v in self.flags.items()})
        self.app.settings_extra[self.KEY] = d

    def engine(self, settings, log, progress, stop):
        from .restore import Restorer
        return Restorer(settings, log=log, progress=progress, stop_event=stop)

    def planned_ops(self, s):
        return (["Changing frame rate"] if s.target_fps else []) + ["Upscaling", "Finishing"]

    def chain(self, s):
        return [t for t, on in (("color", s.then_colorize), ("3d", s.then_3d)) if on]


class AllInOnePage(JobPage):
    KEY = "allinone"
    ACCENT = "#ec4899"
    HOVER = "#db2777"
    ADD_TITLE = "Add videos to remaster"
    HINT = "Drop old films here - one click restores,\nstabilises, colorizes and upscales them"
    START = "✨   Remaster (All-in-One)"
    DONE_LABEL = "Remastering finished!"
    SUFFIX = "Remastered"
    NEXT_OPTIONS = ("3d",)
    MAX_GB = MAX_SIZE_GB
    DEFAULT_GB = 5.0


    def needs_colour(self):
        if hasattr(self, "force_colorize_var") and self.force_colorize_var.get():
            return True
        plans = [getattr(r, "aio_plan", None) for r in self.rows]
        if plans and all(plans):                       # 📋 only when a video's plan colorizes it
            return any(p.get("colorize", {}).get("on") for p in plans)
        try:
            return self.collect().colorize != "Never"
        except Exception:
            return False

    def build_settings(self, left):
        from .allinone import AIOSettings
        s = AIOSettings.from_dict(self.saved)
        c = Card(left, "One-click remaster", step=2)
        from .recommend import button as rec_button
        self.rec_btn = rec_button(c.head, self, "allinone")
        c.pack(fill="x", pady=(0, 14))
        ctk.CTkLabel(c, text="Every video is analysed and gets only the steps it needs (shown below, each with "
                             "the reason) - switch any step on or off, the 🎬 3D conversion included. Each step "
                             "uses the settings from its own tab.", text_color=MUTED,
                     wraplength=520, justify="left", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18)
        self._plan_card(c)
        ctk.CTkLabel(c, text="Colorize with inline color cleanup -> the next enabled step. "
                             "No separate repair scan or clothing-model setup is needed. "
                             "Later steps use the single completed colorized video.",
                     text_color=MUTED, wraplength=520, justify="left", font=ctk.CTkFont(size=12)).pack(
            anchor="w", padx=18, pady=(0, 8))
        fa = ctk.CTkFrame(c, fg_color=CARD_2, corner_radius=14, border_width=2, border_color=self.ACCENT)
        fa.pack(fill="x", padx=18, pady=(10, 2))
        self.fixall_var = ctk.BooleanVar(value=getattr(s, "fixall", False))
        ctk.CTkSwitch(fa, text="🪄  Fix All - let the AI decide and fix everything", variable=self.fixall_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=15, weight="bold"),
                      command=self._fixall_toggle).pack(anchor="w", padx=12, pady=(10, 2))
        ctk.CTkLabel(fa, text="Diagnoses each video, tests several correction strengths on its own frames, scores "
                              "every result for sharpness, leftover noise, blocks, halos and waxy skin, and keeps "
                              "the best - then restores, stabilises, colorizes black & white, upscales, fixes "
                              "faces, smooths motion and repairs the sound as needed. You don't set anything.",
                     text_color=MUTED, wraplength=500, justify="left", font=ctk.CTkFont(size=11)).pack(
            anchor="w", padx=12, pady=(0, 10))
        f = ctk.CTkFrame(c, fg_color="transparent")
        f.pack(fill="x", padx=18, pady=(8, 14))
        f.grid_columnconfigure(1, weight=1)
        self.aio_box = f
        self.r_var = ctk.BooleanVar(value=s.restore)
        self.st_var = ctk.BooleanVar(value=s.stabilize)
        self.titan_var = ctk.BooleanVar(value=getattr(s, "titan", False))
        tt = ctk.CTkFrame(f, fg_color=CARD_2, corner_radius=10)
        tt.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ctk.CTkSwitch(tt, text="🛡  Titan mode (maximum quality)", variable=self.titan_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=14, weight="bold")).pack(side="left",
                                                                                               padx=10, pady=8)
        info_icon(tt, "The flagship setting: every video is analysed (real resolution, grain, compression, "
                      "frame rate) and gets the big Real-ESRGAN x4plus network, face restoration, RIFE motion, "
                      "Quality speed and 5.1 AI surround sound. Slowest - often several times slower - but the "
                      "best this program can do.").pack(side="left", padx=4)
        self.a_var = ctk.BooleanVar(value=getattr(s, "audio", False))
        self.c_var = ctk.StringVar(value=s.colorize)
        self.force_colorize_var = ctk.BooleanVar(value=getattr(s, "force_colorize", False))
        ctk.CTkSwitch(
            f, text="Colorize even if the video is already colored",
            variable=self.force_colorize_var, progress_color=self.ACCENT,
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ctk.CTkLabel(
            f, text="OFF: skip colorization when the scan detects color. ON: force colorization.",
            text_color=MUTED, wraplength=500, justify="left",
        ).grid(row=11, column=0, columnspan=2, sticky="w")
        ctk.CTkLabel(
            f, text="Automatic mode: scan each stage's current video using that tab's mode. "
                    "One pass is bypassed. Manual mode: use manual settings throughout.",
            text_color=MUTED, wraplength=500, justify="left",
        ).grid(row=12, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.u_var = ctk.StringVar(value=s.upscale if s.upscale != "Off" else "Full HD 1080p")
        self.onepass_var = ctk.BooleanVar(value=getattr(s, "one_pass", True))
        op = ctk.CTkFrame(f, fg_color="transparent")
        op.grid(row=8, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ctk.CTkSwitch(op, text="⚡  One pass (faster: read once, saved once)", variable=self.onepass_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        info_icon(op, "All the picture steps run together on every frame - clean-up, colour, then the upscaling AI "
                      "and faces - so the film is decoded once and encoded once: faster, no quality lost to "
                      "in-between files and far less disk space. If your graphics card can't hold all the models at "
                      "once, the program automatically runs the steps one after another instead.").pack(side="left", padx=4)
        from .hdr import PEAKS
        hr = ctk.CTkFrame(f, fg_color="transparent")
        hr.grid(row=9, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ctk.CTkLabel(hr, text="🌈  HDR output", text_color=MUTED, font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        inv = {v: k for k, v in PEAKS.items()}
        self.aio_hdr = ctk.StringVar(value=inv.get(int(getattr(s, "hdr", 0) or 0), "Off"))
        ctk.CTkOptionMenu(hr, values=["Off"] + list(PEAKS), variable=self.aio_hdr, width=300, fg_color=CARD_2,
                          button_color=BORDER, button_hover_color=self.ACCENT).pack(side="left", padx=8)
        info_icon(hr, "The finished film as HDR10 for HDR TVs and projectors: normal brightness stays natural and "
                      "only highlights are expanded - ideal after colorizing. Leave Off for normal TVs.").pack(side="left")
        ctk.CTkLabel(f, text="Order: Restore (including stabilization) → Colorize with inline cleanup → Upscale → Sound → 3D. "
                             "Eligible manual Restore/Upscale jobs can use One pass. Otherwise stages use "
                             "encoded temporary files; each encode can affect quality.",
                     text_color=MUTED, wraplength=500, justify="left", font=ctk.CTkFont(size=11)).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.output_card(left, 3, [])

    def collect(self):
        from .allinone import AIOSettings
        return AIOSettings(restore=bool(self.r_var.get()), stabilize=bool(self.st_var.get()),
                           colorize="Never" if self.c_var.get() == "Never" else "Auto (only black & white)",
                           upscale=self.u_var.get(),
                           force_colorize=bool(self.force_colorize_var.get()),
                           output_format=self.fmt_var.get().lower(), target_size_gb=round(self.size_var.get(), 1),
                           restore_cfg=self.app.tool_settings("restore").to_dict(),
                           color_cfg={**self.app.tool_settings("color").to_dict(), "auto_review": False},
                           upscale_cfg=self.app.tool_settings("upscale").to_dict(),
                           audio=bool(self.a_var.get()), titan=bool(self.titan_var.get()),
                           fixall=bool(self.fixall_var.get()), one_pass=bool(self.onepass_var.get()),
                           then_3d=any(getattr(r, "aio_plan", {}).get("3d", {}).get("on") for r in self.rows),
                           hdr=HDR_PEAKS.get(self.aio_hdr.get(), 0),
                           audio_cfg=self.app.tool_settings("audio").to_dict()
                           if (self.a_var.get() or self.titan_var.get() or self.fixall_var.get()) else {})

    # ------------------------------------------------------------ 📋 per-video plan
    def _plan_card(self, parent):
        from .aio_plan import LABELS, STEPS, UPSCALE_TO
        box = ctk.CTkFrame(parent, fg_color=CARD_2, corner_radius=14, border_width=2, border_color=self.ACCENT)
        box.pack(fill="x", padx=18, pady=(10, 4))
        top = ctk.CTkFrame(box, fg_color="transparent")
        top.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(top, text="📋  Steps for this video", text_color=TEXT,
                     font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        self.plan_pick = ctk.StringVar(value="")
        self.plan_menu = ctk.CTkOptionMenu(top, values=["(no video yet)"], variable=self.plan_pick, width=240,
                                           fg_color=CARD, button_color=BORDER, command=lambda v: self._show_plan())
        self.plan_menu.pack(side="right")
        self.plan_note = ctk.CTkLabel(box, text="Add a video - it is analysed and the steps it needs are suggested "
                                                "here.", text_color=MUTED, wraplength=500, justify="left")
        self.plan_note.pack(anchor="w", padx=12)
        grid = ctk.CTkFrame(box, fg_color="transparent")
        grid.pack(fill="x", padx=12, pady=(4, 4))
        self.plan_vars, self.plan_why, self.plan_sw = {}, {}, {}
        for i, k in enumerate(STEPS):
            v = ctk.BooleanVar(value=False)
            sw = ctk.CTkSwitch(grid, text=LABELS[k], variable=v, width=150, progress_color=self.ACCENT,
                               font=ctk.CTkFont(size=13, weight="bold"), command=lambda k=k: self._plan_changed(k))
            sw.grid(row=i, column=0, sticky="w", pady=3)
            why = ctk.CTkLabel(grid, text="", text_color=MUTED, wraplength=330, justify="left",
                               font=ctk.CTkFont(size=11))
            why.grid(row=i, column=1, sticky="w", padx=(8, 0))
            self.plan_vars[k], self.plan_why[k], self.plan_sw[k] = v, why, sw
        self.plan_up = ctk.StringVar(value="Full HD 1080p")
        self.plan_up_menu = ctk.CTkOptionMenu(grid, values=list(UPSCALE_TO), variable=self.plan_up, width=130,
                                              fg_color=CARD, button_color=BORDER,
                                              command=lambda v: self._plan_changed("upscale_to"))
        self.plan_up_menu.grid(row=STEPS.index("upscale"), column=2, padx=(6, 0))
        bot = ctk.CTkFrame(box, fg_color="transparent")
        bot.pack(fill="x", padx=12, pady=(2, 10))
        ctk.CTkButton(bot, text="↺ Suggested steps", width=140, height=28, fg_color=CARD,
                      command=self._plan_reset).pack(side="left")
        ctk.CTkButton(bot, text="🔍 Analyse again", width=130, height=28, fg_color=CARD,
                      command=lambda: self._analyse_plan(list(self.rows), force=True)).pack(side="left", padx=8)
        self.plan_sum = ctk.CTkLabel(bot, text="", text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold"))
        self.plan_sum.pack(side="left", padx=6)
        self._plan_enable(False)

    def _plan_enable(self, on):
        for w in list(self.plan_sw.values()) + [self.plan_up_menu]:
            try:
                w.configure(state="normal" if on else "disabled")
            except Exception:
                pass

    def _plan_row(self):
        name = self.plan_pick.get()
        for r in self.rows:
            if os.path.basename(r.path) == name and getattr(r, "aio_plan", None):
                return r
        return None

    def _refresh_plan_menu(self):
        names = [os.path.basename(r.path) for r in self.rows if getattr(r, "aio_plan", None)]
        self.plan_menu.configure(values=names or ["(no video yet)"])
        if names and self.plan_pick.get() not in names:
            self.plan_pick.set(names[-1])
        if not names:
            self.plan_pick.set("")
        self._show_plan()

    def _show_plan(self):
        from .aio_plan import STEPS, summary
        r = self._plan_row()
        if r is None:
            self._plan_enable(False)
            self.plan_note.configure(text="Add a video - it is analysed and the steps it needs are suggested here."
                                     if not self.rows else "Analysing the video…")
            self.plan_sum.configure(text="")
            return
        p = r.aio_plan
        self._plan_enable(True)
        for k in STEPS:
            st = p.get(k, {})
            self.plan_vars[k].set(bool(st.get("on")))
            self.plan_why[k].configure(text=("✓ " if st.get("suggested") else "– ") + st.get("why", ""),
                                       text_color=self.ACCENT if st.get("suggested") else MUTED)
            if st.get("disabled"):
                self.plan_sw[k].configure(state="disabled")
        self.plan_up.set(p.get("upscale_to") or "Full HD 1080p")
        self.plan_note.configure(text=f"🔍 {getattr(r, 'aio_summary', '')}")
        self.plan_sum.configure(text="Plan: " + summary(p))

    def _plan_changed(self, k):
        r = self._plan_row()
        if r is None:
            return
        if k == "upscale_to":
            r.aio_plan["upscale_to"] = self.plan_up.get()
            self.show_recommended_size()
        else:
            r.aio_plan[k]["on"] = bool(self.plan_vars[k].get())
            if k == "3d":                      # remembered for the next videos
                self.app.settings_extra["aio_3d"] = bool(self.plan_vars[k].get())
            if k == "stabilize" and r.aio_plan[k]["on"]:
                pass                           # (stabilising runs inside the restore step by itself)
        from .aio_plan import summary
        self.plan_sum.configure(text="Plan: " + summary(r.aio_plan))
        r.set_status("📋 " + summary(r.aio_plan), self.ACCENT)

    def _plan_reset(self):
        r = self._plan_row()
        if r is None or not getattr(r, "aio_a", None):
            return
        r.aio_plan = self._suggest(r.aio_a)
        self._show_plan()
        self._plan_changed("upscale_to")

    def _suggest(self, a):
        from .aio_plan import suggest
        p = suggest(a, want_3d=bool(self.app.settings_extra.get("aio_3d", False)),
                    upscale_default=self.u_var.get() if self.u_var.get() != "Off" else "Full HD 1080p")
        for k, v in p.items():
            if isinstance(v, dict):
                v["suggested"] = bool(v.get("on")) and k != "3d"
        return p

    def add_paths(self, paths):
        before = set(self.rows)
        super().add_paths(paths)
        added = [r for r in self.rows if r not in before]
        if added:
            self._analyse_plan(added)         # 📋 always: every video gets its own plan

    def _analyse_plan(self, rows, force=False):
        rows = [r for r in rows if force or not getattr(r, "aio_plan", None)]
        if not rows:
            return
        self.plan_note.configure(text="🔍 Analysing the video to plan its steps…")

        def work():
            from .smart import analyse, for_tab
            from .smart_gui import vram
            for r in rows:
                try:
                    self.msgs.put(("row", (r, "🔍 Analysing the video…", self.ACCENT)))
                    a = analyse(r.path, log=self.log)
                    o, _ = for_tab("allinone", a, vram(self.app))

                    def done(r=r, a=a, o=o):
                        from .aio_plan import summary
                        r.smart_o, r.aio_a, r.aio_summary = o, a, a.get("summary", "")
                        r.smart_a = a
                        r.aio_plan = self._suggest(a)
                        r.set_status("📋 " + summary(r.aio_plan), self.ACCENT)
                        self.plan_pick.set(os.path.basename(r.path))
                        self._refresh_plan_menu()
                        self.show_recommended_size()
                    self.ui.put(done)
                except Exception as e:      # noqa
                    self.log(f"All-in-One could not analyse {os.path.basename(r.path)}: {e} - the usual "
                             "automatic steps are used for it")
                    self.msgs.put(("row", (r, "Waiting", MUTED)))
        threading.Thread(target=work, daemon=True).start()

    def row_settings(self, settings, row):
        """The video's tuned settings, then ITS plan (only the steps chosen for it)."""
        import copy
        s = super().row_settings(settings, row)
        p = getattr(row, "aio_plan", None)
        if p:
            from .aio_plan import apply
            s = apply(copy.deepcopy(s), p)
            s = self.apply_size(s, row)              # 💾 the size follows the plan's final resolution
        return s

    def chain(self, s):
        return ["3d"] if getattr(s, "then_3d", False) else []

    def recommended_size(self, row, s=None):
        """The size for the resolution THIS video's plan ends at (upscaled or not)."""
        if s is None and getattr(row, "aio_plan", None):
            import copy
            from .aio_plan import apply
            try:
                s = apply(copy.deepcopy(self.collect()), row.aio_plan)
            except Exception:
                s = None
        return super().recommended_size(row, s)

    def _remove(self, row):
        super()._remove(row)
        try:
            self._refresh_plan_menu()
        except Exception:
            pass

    def _fixall_toggle(self):
        on = bool(self.fixall_var.get())
        for w in self.aio_box.winfo_children():
            for x in [w] + list(w.winfo_children()):
                try:
                    x.configure(state="disabled" if on else "normal")
                except Exception:
                    pass

    def apply_smart(self, o, why, a):
        self.r_var.set(bool(o["restore"]))
        self.st_var.set(bool(o["stabilize"]))
        self.c_var.set(o["colorize"])
        if o["upscale"] != "Off":               # (the per-video 📋 plan decides whether to upscale at all)
            self.u_var.set(o["upscale"])
        self.a_var.set(bool(o["audio"]))
        self.smart_vars(o, {})

    def planned_ops(self, s):
        if getattr(s, "fixall", False):     # the plan is made per video at run time
            return ["🪄 Fix All: diagnosing & tuning", "Step 1/4 · Restore: Restoring", "Step 2/4 · Colorize: Colorizing",
                    "Step 3/4 · Upscale: Upscaling", "Audio: Restoring audio", "Finishing"]
        steps = []
        if s.restore:
            steps.append("Restore" + (" + stabilise" if s.stabilize else ""))
        if s.colorize != "Never":
            steps.append("Colorize")
        if s.upscale != "Off":
            steps.append(f"Upscale ({s.upscale})")
        if getattr(s, "audio", False) or getattr(s, "titan", False):
            steps.append("Audio")
        pic = [x for x in steps if x != "Audio"]
        if getattr(s, "one_pass", True) and len(pic) > 1:          # ⚡ one pass: one row for all picture steps
            label = "One pass · " + " + ".join(pic)
            ops = []
            if s.stabilize and s.restore:
                ops += [f"{label}: Stabilising: analysing motion", f"{label}: Stabilising: smoothing camera"]
            ops += [f"{label}: All steps at once", f"{label}: Finishing"]
            if "Audio" in steps:
                ops += ["Audio: Restoring audio", "Audio: Upmixing", "Audio: Finishing"]
            return ops
        n = len(steps)
        ops = []
        for i, name in enumerate(steps, 1):
            label = f"Step {i}/{n} · {name}"
            if name.startswith("Restore"):
                if s.stabilize:
                    ops += [f"{label}: Stabilising: analysing motion", f"{label}: Stabilising: smoothing camera"]
                ops += [f"{label}: Restoring", f"{label}: Finishing"]
            elif name == "Colorize":
                ops += [f"{label}: Colorizing", f"{label}: Finishing"]
            elif name == "Audio":
                ops += ["Audio: Restoring audio", "Audio: Upmixing", "Audio: Finishing"]
            else:
                ops += [f"{label}: Upscaling", f"{label}: Finishing"]
        return ops

    def engine(self, settings, log, progress, stop):
        from .allinone import AllInOne
        return AllInOne(settings, log=log, progress=progress, stop_event=stop)
