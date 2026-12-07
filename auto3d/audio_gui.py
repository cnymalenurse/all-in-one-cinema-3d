# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔊 Audio tab: restore the sound track and upmix to 5.1 / 7.1."""
import customtkinter as ctk

from .config import MAX_SIZE_GB
from .gui import BORDER, CARD_2, MUTED, Card
from .jobpage import JobPage
from .tutorial import info_icon


class AudioPage(JobPage):
    KEY = "audio"
    COLOR_FIX = False         # the picture is copied untouched on this tab
    LIVE_PREVIEW = False      # the picture is not changed here - listen with ▶ Before / ▶ After
    ACCENT = "#a855f7"
    HOVER = "#9333ea"
    ADD_TITLE = "Add videos whose sound you want to improve"
    HINT = "Drop videos here\nor click “Add videos”"
    START = "🔊   Restore & upmix sound"
    DONE_LABEL = "Sound restored!"
    SUFFIX = "Sound"
    STEP = "audio"
    NEXT_OPTIONS = ("3d",)
    PREVIEW_TITLE = "Before / after (sound picture - hum shows as a bright line)"
    MAX_GB = MAX_SIZE_GB
    SHOW_SIZE = False

    def build_settings(self, left):
        from .audio import CODECS, METHODS, UPMIX, AudioSettings
        s = AudioSettings.from_dict(self.saved)
        # ---- step 2: clean up
        c = Card(left, "Clean up the sound", step=2)
        from .recommend import button as rec_button
        self.rec_btn = rec_button(c.head, self, "audio")
        c.pack(fill="x", pady=(0, 14))
        ctk.CTkLabel(c, text="Removes mains hum, rumble, hiss, clicks & crackle and distortion from old "
                             "soundtracks, makes dialogue clearer and evens out the volume. The video is copied "
                             "untouched and the original sound is kept as a second track.",
                     text_color=MUTED, wraplength=520, justify="left", font=ctk.CTkFont(size=12)).pack(
            anchor="w", padx=18)
        f = ctk.CTkFrame(c, fg_color="transparent")
        f.pack(fill="x", padx=18, pady=(8, 14))
        f.grid_columnconfigure(1, weight=1)
        self.auto_var = ctk.BooleanVar(value=s.auto)
        a = ctk.CTkFrame(f, fg_color="transparent")
        a.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ctk.CTkSwitch(a, text="Automatic (listen to the track and choose everything)", variable=self.auto_var,
                      progress_color=self.ACCENT, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._toggle).pack(side="left")
        info_icon(a, "Recommended. Measures the noise floor, finds mains hum (50 or 60 Hz) and counts clicks "
                     "on sample spots of the track, then sets the filters for you.").pack(side="left", padx=4)
        self.label_row(f, 1, "Mains hum", "Low buzz from old recordings: 60 Hz (USA/Canada) or 50 Hz "
                                          "(Europe/most of the world). Auto detects it.")
        self.hum_var = ctk.StringVar(value={"auto": "Auto", "off": "Off", "50": "50 Hz", "60": "60 Hz"}.get(s.hum,
                                                                                                         "Auto"))
        self.hum_seg = ctk.CTkSegmentedButton(f, values=["Auto", "Off", "50 Hz", "60 Hz"], variable=self.hum_var,
                                              selected_color=self.ACCENT)
        self.hum_seg.grid(row=1, column=1, sticky="w")
        self.vars, self.manual = {}, []
        for r, (key, text, tip) in enumerate((
                ("hiss", "Hiss & tape noise", "Removes the steady 'shhh' of tape and optical soundtracks."),
                ("clicks", "Clicks & crackle", "Removes pops and crackle from film and vinyl sources."),
                ("dialogue", "Dialogue clarity", "Brings voices forward from music and effects.")), start=2):
            v = ctk.DoubleVar(value=getattr(s, key))
            sl, _ = self.slider_row(f, r, text, tip, v, 0, 1, "{:.0%}")
            self.vars[key] = v
            if key != "dialogue":
                self.manual.append(sl)
        self.loud_var = ctk.BooleanVar(value=s.loudness)
        lb = ctk.CTkFrame(f, fg_color="transparent")
        lb.grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ctk.CTkSwitch(lb, text="Cinema loudness levelling", variable=self.loud_var,
                      progress_color=self.ACCENT).pack(side="left")
        info_icon(lb, "Evens out the volume (EBU R128, -24 LUFS) so you don't have to reach for the remote "
                      "between quiet dialogue and loud scenes - without squashing the dynamics.").pack(
            side="left", padx=4)

        # ---- step 3: surround
        u = Card(left, "Surround sound", step=3)
        u.pack(fill="x", pady=(0, 14))
        g = ctk.CTkFrame(u, fg_color="transparent")
        g.pack(fill="x", padx=18, pady=(4, 14))
        g.grid_columnconfigure(1, weight=1)
        self.label_row(g, 0, "Channels", "Turn a mono or stereo track into 5.1 or 7.1 surround for a home "
                                         "theater. 'Keep channels' only restores it.")
        self.up_var = ctk.StringVar(value=s.upmix if s.upmix in UPMIX else "5.1 surround")
        ctk.CTkSegmentedButton(g, values=list(UPMIX), variable=self.up_var, selected_color=self.ACCENT).grid(
            row=0, column=1, sticky="w")
        self.label_row(g, 1, "Method", "AI separation (Demucs, free) splits voices from music & effects: voices "
                                       "go to the centre speaker, music & effects around you, bass to the "
                                       "subwoofer. Best result, but slower (a few minutes per hour of film on a "
                                       "GPU). Classic uses FFmpeg's surround upmixer - fast.")
        inv = {v: k for k, v in METHODS.items()}
        self.method_var = ctk.StringVar(value=inv.get(s.method, list(METHODS)[0]))
        ctk.CTkOptionMenu(g, values=list(METHODS), variable=self.method_var, width=280, fg_color=CARD_2,
                          button_color=BORDER).grid(row=1, column=1, sticky="w")
        self.label_row(g, 2, "Audio format", "E-AC3 / AC3 play on every AV receiver and TV. FLAC is lossless "
                                             "(MKV). 7.1 is always saved as FLAC or AAC.")
        cinv = {v: k for k, v in CODECS.items()}
        self.codec_var = ctk.StringVar(value=cinv.get(s.codec, list(CODECS)[0]))
        ctk.CTkOptionMenu(g, values=list(CODECS), variable=self.codec_var, width=280, fg_color=CARD_2,
                          button_color=BORDER).grid(row=2, column=1, sticky="w")
        self.keep_var = ctk.BooleanVar(value=s.keep_original)
        ctk.CTkCheckBox(g, text="Keep the original sound as a second track", variable=self.keep_var).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

        # ---- listen
        lc = ctk.CTkFrame(left, fg_color="transparent")
        lc.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(lc, text="🎧 After 👁 Preview:", text_color=MUTED).pack(side="left", padx=(6, 6))
        for t, k in (("▶ Before", 0), ("▶ After", 1)):
            ctk.CTkButton(lc, text=t, width=90, fg_color=CARD_2, hover_color=self.ACCENT,
                          command=lambda k=k: self._listen(k)).pack(side="left", padx=3)
        ctk.CTkButton(lc, text="■", width=40, fg_color=CARD_2, hover_color=BORDER,
                      command=self._stop_listen).pack(side="left", padx=3)
        # ---- step 4: 📝 AI subtitles
        from .subtitles_ai import LANGS, TRANSLATE_TO
        sc = Card(left, "📝 AI subtitles", step=4)
        sc.pack(fill="x", pady=(0, 14))
        sg = ctk.CTkFrame(sc, fg_color="transparent")
        sg.pack(fill="x", padx=18, pady=(4, 14))
        sg.grid_columnconfigure(1, weight=1)
        self.subs_var = ctk.BooleanVar(value=getattr(s, "subs", False))
        sw = ctk.CTkFrame(sg, fg_color="transparent")
        sw.grid(row=0, column=0, columnspan=2, sticky="w")
        ctk.CTkSwitch(sw, text="Create subtitles with AI (Whisper)", variable=self.subs_var,
                      progress_color=self.ACCENT).pack(side="left")
        info_icon(sw, "Whisper (free, runs on this PC) listens to the restored sound and writes the dialogue as "
                      "subtitles: saved as an .srt file next to the video and embedded as a subtitle track. Silence "
                      "and music are skipped. Converting the video to 3D afterwards makes them 3D subtitles. Uses "
                      "the large-v3 model on 10 GB+ GPUs (best), medium on 6 GB+, small otherwise. About 2-6 "
                      "minutes per hour of film on a GPU. Installed and downloaded on first use.").pack(side="left", padx=4)
        self.label_row(sg, 1, "Spoken language", "Auto-detect works for almost every film; choose the language if "
                                                 "the film starts with music or another language.")
        self.subs_lang_var = ctk.StringVar(value=getattr(s, "subs_lang", "Auto-detect"))
        ctk.CTkOptionMenu(sg, values=list(LANGS), variable=self.subs_lang_var, width=200, fg_color=CARD_2,
                          button_color=BORDER).grid(row=1, column=1, sticky="w")
        self.label_row(sg, 2, "Translate to", "English: Whisper translates directly. Other languages: via English "
                                              "with the free Helsinki-NLP OPUS-MT translation models.")
        self.subs_tr_var = ctk.StringVar(value=getattr(s, "subs_translate", TRANSLATE_TO[0]))
        ctk.CTkOptionMenu(sg, values=TRANSLATE_TO, variable=self.subs_tr_var, width=200, fg_color=CARD_2,
                          button_color=BORDER).grid(row=2, column=1, sticky="w")
        self._toggle()
        self.output_card(left, 5, [("3d", "Convert it to 3D afterwards")])

    def _toggle(self):
        on = not self.auto_var.get()
        for w in self.manual:
            w.configure(state="normal" if on else "disabled")
        self.hum_seg.configure(state="normal" if on else "disabled")

    def apply_smart(self, o, why, a):
        from .audio import METHODS
        self.auto_var.set(True)
        self.up_var.set(o.get("upmix", "5.1 surround"))
        inv = {v: k for k, v in METHODS.items()}
        self.method_var.set(inv.get(o.get("method", "ai"), self.method_var.get()))
        self.loud_var.set(bool(o.get("loudness", True)))
        self.hum_var.set({"auto": "Auto", "off": "Off", "50": "50 Hz", "60": "60 Hz"}.get(o.get("hum", "auto"), "Auto"))
        from .audio import CODECS
        cinv = {v: k for k, v in CODECS.items()}
        if o.get("codec") in cinv:
            self.codec_var.set(cinv[o["codec"]])
        self.smart_vars(o, dict(self.vars, keep_original=self.keep_var))
        self._toggle()

    def _listen(self, k):
        from .audio import PREVIEW_DIR, play
        import os
        wav = os.path.join(PREVIEW_DIR, "before.wav" if k == 0 else "after.wav")
        if not os.path.exists(wav):
            self.log("Press 👁 Preview first to make a 12-second listening sample.")
            return
        play(wav)

    def _stop_listen(self):
        from .audio import stop_playing
        stop_playing()

    def collect(self):
        from .audio import CODECS, METHODS, AudioSettings
        hum = {"Auto": "auto", "Off": "off", "50 Hz": "50", "60 Hz": "60"}[self.hum_var.get()]
        return AudioSettings(auto=bool(self.auto_var.get()), hum=hum, declip=True,
                             loudness=bool(self.loud_var.get()), upmix=self.up_var.get(),
                             method=METHODS.get(self.method_var.get(), "ai"),
                             codec=CODECS.get(self.codec_var.get(), "eac3"), keep_original=bool(self.keep_var.get()),
                             output_format=self.fmt_var.get().lower(),
                             then_3d=bool(self.chain_vars["3d"].get()),
                             subs=bool(self.subs_var.get()), subs_lang=self.subs_lang_var.get(),
                             subs_translate=self.subs_tr_var.get(),
                             **{k: round(v.get(), 2) for k, v in self.vars.items()})

    def engine(self, settings, log, progress, stop):
        from .audio import AudioEngine
        return AudioEngine(settings, log=log, progress=progress, stop_event=stop)

    def planned_ops(self, s):
        ops = ["Restoring audio"]
        if s.upmix != "Keep channels":
            ops += ["Separating voices (AI)", "Building surround"] if s.method == "ai" else ["Upmixing"]
        if s.loudness:
            ops.append("Levelling loudness")
        if getattr(s, "subs", False):
            ops += ["Preparing speech", "Making subtitles"]
        return ops + ["Finishing"]

    def chain(self, s):
        return ["3d"] if s.then_3d else []
